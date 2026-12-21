// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Project-owned resident adapter for the installed TensorRT Edge-LLM SDK.
// Uses the public request/runtime API; the installed example binary is untouched.
#include "common/checkMacros.h"
#include "common/trtUtils.h"
#include "profileFormatter.h"
#include "profiling/metrics.h"
#include "profiling/timer.h"
#include "requestFileParser.h"
#include "runtime/llmInferenceRuntime.h"
#include "runtime/streaming.h"
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <malloc.h>
#include <sstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>

using namespace trt_edgellm;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double milliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static Json processMemory()
{
    Json result;
    auto heap = ::mallinfo2();
    result["heap_arena_bytes"] = heap.arena;
    result["heap_in_use_bytes"] = heap.uordblks;
    result["heap_free_bytes"] = heap.fordblks;
    result["heap_mmapped_bytes"] = heap.hblkhd;
    std::ifstream smaps("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(smaps, line))
    {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        auto key = line.substr(0, colon);
        if (key == "Rss" || key == "Pss" || key == "Anonymous" || key == "Swap" || key == "Private_Dirty")
        {
            std::istringstream field(line.substr(colon + 1));
            uint64_t kib = 0;
            if (field >> kib) result[key + "_kib"] = kib;
        }
    }
    return result;
}

static Json trimUnusedHeap()
{
    Json result = {{"before", processMemory()}};
    auto start = Clock::now();
    result["released_pages"] = ::malloc_trim(0) != 0;
    result["elapsed_ms"] = milliseconds(start);
    result["after"] = processMemory();
    return result;
}

static void sendJson(int fd, Json const& value)
{
    std::string payload = value.dump() + "\n";
    size_t sent = 0;
    while (sent < payload.size())
    {
        ssize_t n = ::write(fd, payload.data() + sent, payload.size() - sent);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("Resident completion pipe closed.");
        sent += static_cast<size_t>(n);
    }
}

static void atomicJson(std::string const& path, Json const& value)
{
    std::string temporary = path + ".tmp";
    {
        std::ofstream out(temporary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << value.dump(2) << '\n';
        out.close();
    }
    std::filesystem::rename(temporary, path);
}

static bool validId(std::string const& id)
{
    return id.size() == 32 && std::all_of(id.begin(), id.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

static Json messagesJson(rt::LLMGenerationRequest const& request)
{
    Json messages = Json::array();
    for (auto const& message : request.requests.at(0).messages)
    {
        Json content = Json::array();
        for (auto const& item : message.contents)
        {
            if (item.type != "image" && item.type != "text")
                throw std::runtime_error("Only image and text requests are supported.");
            content.push_back({{"type", item.type}, {item.type, item.content}});
        }
        messages.push_back({{"role", message.role}, {"content", content}});
    }
    return messages;
}

int main(int argc, char** argv)
{
    std::string engine, vision, runtimeId;
    int replyFd = -1;
    pid_t parentPid = -1;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        std::string key = argv[i], value = argv[i + 1];
        if (key == "--engineDir") engine = value;
        else if (key == "--multimodalEngineDir") vision = value;
        else if (key == "--runtimeId") runtimeId = value;
        else if (key == "--protocolFd") replyFd = std::stoi(value);
        else if (key == "--parentPid") parentPid = static_cast<pid_t>(std::stol(value));
        else return 2;
    }
    if (engine.empty() || vision.empty() || !validId(runtimeId) || replyFd < 0 || parentPid <= 1) return 2;
    // Linux PR_SET_PDEATHSIG tracks the creating thread, which is a short-lived
    // request thread in the web app. Use owner-held pipe EOF/closure for process
    // lifetime instead, so completing that thread does not kill a reusable runtime.
    if (::getppid() != parentPid) return 2;
    auto launched = Clock::now();
    cudaStream_t stream = nullptr;
    std::unique_ptr<rt::LLMInferenceRuntime> runtime;
    try
    {
        auto plugins = loadEdgellmPluginLib();
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        rt::ContextCacheConfig cache;
        cache.enabled = false;
        cache.encoderEmbeddingCacheBudgetBytes = 0;
        std::unordered_map<std::string, std::string> loras;
        runtime = std::make_unique<rt::LLMInferenceRuntime>(engine, vision, loras, stream, cache);
        bool graphCaptured = runtime->captureDecodingCUDAGraph(stream);
        auto initializationTrim = trimUnusedHeap();
        sendJson(replyFd, {{"type", "ready"}, {"runtime_id", runtimeId}, {"pid", ::getpid()},
                          {"initialization_ms", milliseconds(launched)}, {"cuda_graph_captured", graphCaptured},
                          {"allocator_trim", initializationTrim}});
        char line[16385];
        uint64_t sequence = 0;
        while (std::cin.getline(line, sizeof(line)))
        {
            std::string id;
            try
            {
                auto packet = Json::parse(line);
                id = packet.at("request_id").get<std::string>();
                if (!validId(id) || packet.at("runtime_id") != runtimeId)
                    throw std::runtime_error("Invalid resident request identity.");
                std::string input = packet.at("input_file"), output = packet.at("output_file"), profile = packet.at("profile_file");
                if (std::filesystem::exists(output) || std::filesystem::exists(profile))
                    throw std::runtime_error("Output artifacts already exist; requests cannot be replayed.");
                if (std::filesystem::file_size(input) > 1024 * 1024)
                    throw std::runtime_error("Input JSON exceeds one MiB.");
                auto parsed = exampleUtils::parseRequestFile(input, 1);
                if (!parsed.first.empty() || parsed.second.size() != 1 || parsed.second[0].requests.size() != 1)
                    throw std::runtime_error("Exactly one request and no LoRA overrides are permitted.");
                auto& request = parsed.second[0];
                if (request.maxGenerateLength < 1 || request.maxGenerateLength > 200 || request.enableThinking)
                    throw std::runtime_error("Unsupported generation limits.");
                request.contextCacheLookupPolicy = rt::ContextCacheLookupPolicy::kBypass;
                auto messages = messagesJson(request);
                auto prefillBefore = runtime->getPrefillMetrics();
                auto generationBefore = runtime->getGenerationMetrics();
                auto multimodalBefore = runtime->getMultimodalMetrics();
                gTimer.reset();
                setProfilingEnabled(true);
                auto started = Clock::now();
                rt::LLMGenerationResponse response;
                bool ok = runtime->handleRequest(request, response, stream, false);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                double inferenceMs = milliseconds(started);
                if (!ok || response.outputTexts.size() != 1 || response.finishReasons.size() != 1)
                    throw std::runtime_error("Cosmos could not complete this image request.");
                Json responseJson = {{"batch_idx", 0}, {"request_idx", 0}, {"messages", messages},
                    {"output_text", sanitizeUtf8ForJson(response.outputTexts[0])},
                    {"finish_reason", rt::finishReasonName(response.finishReasons[0])}};
                if (!request.formattedRequests.empty())
                    responseJson["formatted_complete_request"] = request.formattedRequests[0].formattedCompleteRequest;
                Json outputJson = {{"input_file", input}, {"request_id", id}, {"runtime_id", runtimeId},
                    {"responses", Json::array({responseJson})}, {"runtime_sequence", ++sequence}};
                auto const& prefillAfter = runtime->getPrefillMetrics();
                auto const& generationAfter = runtime->getGenerationMetrics();
                auto multimodalAfter = runtime->getMultimodalMetrics();
                metrics::LLMPrefillMetrics prefill;
                prefill.recordRun(prefillAfter.reusedTokens - prefillBefore.reusedTokens,
                    prefillAfter.computedTokens - prefillBefore.computedTokens,
                    prefillAfter.prunedTokens - prefillBefore.prunedTokens);
                metrics::LLMGenerationMetrics generation;
                generation.recordRun(generationAfter.generatedTokens - generationBefore.generatedTokens);
                metrics::MultimodalMetrics multimodal;
                multimodal.recordRun(multimodalAfter.totalImages - multimodalBefore.totalImages,
                    multimodalAfter.totalImageTokens - multimodalBefore.totalImageTokens,
                    multimodalAfter.totalAudios - multimodalBefore.totalAudios,
                    multimodalAfter.totalAudioTokens - multimodalBefore.totalAudioTokens);
                Json profileJson;
                addJsonPrefillSummary(profileJson, prefill);
                addJsonGenerationSummary(profileJson, generation);
                addJsonMultimodalSummary(profileJson, multimodal);
                addJsonTimingStages(profileJson);
                profileJson["wall_clock"] = {{"total_time_ms", inferenceMs}, {"generated_tokens", generation.generatedTokens}};
                profileJson["request_id"] = id;
                profileJson["runtime_id"] = runtimeId;
                profileJson["runtime_sequence"] = sequence;
                profileJson["memory_note"] = "Weights remain resident; system memory is sampled by the Python owner.";
                setProfilingEnabled(false);
                // Drop per-request image/input buffers after all GPU work is done.
                // Trimming only releases allocator pages already unused by live objects.
                parsed.second.clear();
                auto requestTrim = trimUnusedHeap();
                profileJson["allocator_trim"] = requestTrim;
                atomicJson(profile, profileJson);
                atomicJson(output, outputJson);
                sendJson(replyFd, {{"type", "completed"}, {"request_id", id}, {"runtime_id", runtimeId},
                    {"input_file", input}, {"output_file", output}, {"profile_file", profile},
                    {"inference_ms", inferenceMs}, {"runtime_sequence", sequence}, {"allocator_trim", requestTrim}});
            }
            catch (std::exception const& error)
            {
                sendJson(replyFd, {{"type", "failed"}, {"request_id", id}, {"runtime_id", runtimeId},
                                  {"error", std::string(error.what()).substr(0, 2000)}});
                throw; // A failed request cannot contaminate the next request.
            }
        }
        runtime.reset();
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::cin.eof() ? 0 : 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "Resident Cosmos failed: " << error.what() << '\n';
        return 1;
    }
}
