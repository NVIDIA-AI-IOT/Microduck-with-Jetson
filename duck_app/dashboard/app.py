# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live chat sessions, model execution, and run lifecycle."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from ..config import ROOT, LLM_MODEL, MODEL_PROFILE, SIMULATION
from ..perception.cosmos import CosmosLowMemory
from ..perception.vision_backend import make_analyzer
from ..agent.planner_pool import PersistentPlanner
from ..agent.hermes_host import validate_request
from ..agent.action_reply import CANCELLED_REPLY, FAILED_REPLY, motion_reply, result_message
from ..agent.robot_tools import validate_tool
from ..supervised.live_settings import load_settings
from .session import Conversation
from .connection import describe_connection
from .telemetry import HostTelemetry


class BusyError(Exception):
    pass

class LiveApp:
    def __init__(self, bridge, runs=None, planner=None, analyzer=None, settings=None):
        self.settings=settings or load_settings()
        self.host_telemetry = HostTelemetry()
        # These are the configured server model IDs validated by startup, not
        # UI brand names. Each run keeps its own snapshot for historical labels.
        self.model_roles = {
            name: {'model': role.model, 'api': role.api}
            for name in ('llm', 'vlm') if (role := MODEL_PROFILE.role(name)) is not None
        }
        self.bridge=bridge;self.lock=threading.RLock();self.active=None;self.generation=0
        profile = os.environ.get('DUCK_PLANNER_PROFILE', 'native')
        if profile not in {'native', 'compact'}:
            raise ValueError('DUCK_PLANNER_PROFILE must be native or compact')
        if planner is not None:
            self.planner = planner
        else:
            worker = 'compact_planner.py' if profile == 'compact' else 'hermes_host.py'
            self.planner = PersistentPlanner(
                worker_script=ROOT/'duck_app'/'agent'/worker,timeout_s=self.settings.agent_timeout_seconds,request_validator=validate_request)
        self.analyzer=analyzer if analyzer is not None else make_analyzer(
            MODEL_PROFILE,execution_mode='resident',resident_idle_timeout_s=0,max_image_side=512)
        self.cancel=threading.Event();self.startup={'state':'pending'}
        self.runs={};self.messages=[];self.token=secrets.token_urlsafe(32)
        self.path = Path(runs or os.environ.get('DUCK_LIVE_RUNS') or ROOT / 'data/live-runs').expanduser()
        self.path.mkdir(parents=True, exist_ok=True)
        self.conversation=Conversation(self.path/'conversation.json', self.settings.history_max_turns)
        self.closing=False;self.last_viewer=0
        self.scene_reset_launcher=None;self.resetting_scene=False
        # Restore recorded conversations for display only. Never replay a request.
        saved=sorted(self.path.glob('*.json'),key=lambda p:p.stat().st_mtime)[-40:]
        for path in saved:
            try:
                run=json.loads(path.read_text());key=run['id']
                if not re.fullmatch(r'[a-f0-9]{32}',key) or not isinstance(run['message'],str):continue
                if run['status'] in {'thinking','executing'}:
                    run['status']='interrupted';run['response']='Interrupted during restart; this command was not replayed.'
                self.runs[key]=run
                if run.get('chat_id')!=self.conversation.chat_id:continue
                self.messages.extend([
                    {'id': key + 'u', 'role': 'user', 'text': run['message'], 'source': run.get('source', 'text')},
                    self._assistant_message(run),
                ])
            except (ValueError,KeyError,TypeError,OSError):continue

    @staticmethod
    def _assistant_message(run):
        return {
            'id': run['id'] + 'a',
            'role': 'assistant',
            'text': run.get('response') or run.get('error', 'No response recorded.'),
            'status': run['status'],
            'tool': (run.get('hermes') or {}).get('decision'),
            'result': run.get('result'),
            'error': run.get('error'),
            'operator_stop': copy.deepcopy(run.get('operator_stop')),
            'model_roles': copy.deepcopy(run.get('model_roles', {})),
        }

    def save(self, run):
        temporary=self.path/(run['id']+'.tmp')
        temporary.write_text(json.dumps(run,indent=2))
        temporary.replace(self.path/(run['id']+'.json'))

    def prepare_models(self):
        """Preload engines and warm routing without executing a robot tool."""
        self.startup={'state':'loading'}
        folder=self.path/'startup'/uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            proposal=self.planner('Initialize Hermes.',{'warmup':True},folder/'planner',self.cancel)
            if not proposal.get('ok'):raise RuntimeError(proposal.get('error','Planner warmup failed'))
            self.startup['planner']=proposal.get('planner_metrics')
            self.startup['cosmos']=self.analyzer.prepare(folder,self.cancel)
            self.startup['state']='ready'
        except Exception as exc:
            self.startup.update(state='failed',error=str(exc))
        return copy.deepcopy(self.startup)

    def connection_info(self, robot=None):
        provider_info = getattr(self.bridge, 'connection_info', None)
        if callable(provider_info):
            descriptor = provider_info()
            if isinstance(descriptor, dict) and descriptor.get('schema') == 'microduck.connection.v1':
                return descriptor
        snapshot = self.bridge.status() if robot is None else robot
        return describe_connection(snapshot, getattr(self, 'scene_view', None))

    def status(self, heartbeat=True):
        with self.lock:
            if heartbeat:self.last_viewer=time.monotonic()
            host = self.host_telemetry.sample()
            robot={**self.bridge.status(),'execution_mode':self.settings.execution_mode,
                   'limits':{'cpu_temperature_c':None if SIMULATION else self.settings.cpu_max_c,'battery_min_percent':self.settings.battery_min_percent}}
            provider_configuration = getattr(self, 'provider_configuration', None)
            return {'robot':robot,'connection':self.connection_info(robot),
                    'provider_config':provider_configuration.public() if provider_configuration is not None else None,
                    'messages':copy.deepcopy(self.messages[-80:]),
                    'chat_id':self.conversation.chat_id,
                    'can_reset_scene':bool(self.scene_reset_launcher),'resetting_scene':self.resetting_scene,
                    'active':copy.deepcopy(self.runs.get(self.active)),'csrf_token':self.token,
                    'model':LLM_MODEL,'model_profile':MODEL_PROFILE.name,'chat_backend':'Hermes','live_mode':True,
                    'model_roles':copy.deepcopy(self.model_roles),
                    'models':{'startup':copy.deepcopy(self.startup),
                              'planner':self.planner.status(),'cosmos':self.analyzer.runtime_status()},
                    'host':host,'memory':{key:host['memory'][key] for key in
                                         ('total_mib','available_mib','swap_used_mib')}}

    def start(self, payload, *, source='text'):
        if (not isinstance(payload,dict) or set(payload) != {'request_id', 'message'}):
            raise ValueError('Expected request_id and message.')
        key=payload['request_id'];prompt=payload['message']
        if not isinstance(key,str) or not re.fullmatch(r'[a-f0-9]{32}',key):raise ValueError('Invalid request ID.')
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode())>500:raise ValueError('Use a message of 1 to 500 bytes.')
        with self.lock:
            if key in self.runs:
                if self.runs[key]['message']!=prompt:raise ValueError('Request ID already belongs to another message.')
                return copy.deepcopy(self.runs[key])
            saved=self.path/(key+'.json')
            if saved.exists():
                old=json.loads(saved.read_text())
                if old['message']!=prompt:raise ValueError('Request ID already belongs to another message.')
                if old['status'] in {'thinking','executing'}:
                    old['status']='interrupted';old['response']='Interrupted during restart; this command was not replayed.'
                return old
            if self.active or self.closing or self.resetting_scene:raise BusyError('Wait for the current request, or press Stop.')
            run={'id':key,'message':prompt,'status':'thinking','created_at':time.time(),'response':None,
                 'chat_id':self.conversation.chat_id,'source':source,
                 'model_roles':copy.deepcopy(self.model_roles)}
            status=self.bridge.status();shared=status.get('shared_control') or {}
            run['control_context']={k:shared.get(k) for k in ('manual_epoch','control_session')}
            run['camera_epoch']=status.get('camera_epoch')
            self.runs[key]=run;self.active=key;generation=self.generation
            self.cancel=threading.Event()
            self.messages.append({'id':key+'u','role':'user','text':prompt,'source':source})
            self.save(run)
            threading.Thread(target=self._turn,args=(key,generation),daemon=True).start()
            return copy.deepcopy(run)

    def _execute_tool(self, name, args, run, generation, folder, cancel):
        if (self.settings.execution_mode!='live' and name in {'robot_action','play_sound'}
                and args.get('action')!='stop'):
            raise RuntimeError('Preview mode: no robot command sent. The configured model has not passed live-control validation.')
        if name=='robot_action' and args['action'] != 'stop':
            current=self.bridge.status();context=run.get('control_context') or {}
            if current.get('camera_epoch')!=run.get('camera_epoch'):raise RuntimeError('Camera connection changed; send a new request')
            if context.get('control_session') and any((current.get('shared_control') or {}).get(k)!=v for k,v in context.items()):
                raise RuntimeError('Control changed while planning; send a new request')
        if name=='robot_status':
            result=self.bridge.finish(self.bridge.begin('status'))
            status=self.bridge.status()
            return {'ok':True,**result,'settings':self.settings.public(),
                    'control':status.get('shared_control'),
                    'viewpoints':status.get('viewpoints',{'views':[]}),
                    'tof':status.get('tof')}
        elif name=='play_sound':
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped; sound cancelled')
                run['status']='executing';self.save(run);future=self.bridge.begin('chirp')
            sound_started=time.monotonic();result=self.bridge.finish(future,5)
            if result.get('accepted') is not True:raise RuntimeError('The duck did not accept the chirp')
            run['timings']['robot_s']=round(time.monotonic()-sound_started,4)
            run['result']=result;run['response']='Sent one short chirp to the duck.';run['status']='complete'
        elif name=='inspect_scene':
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped before image analysis')
                run['status']='executing';run['stage']='cosmos';self.save(run)
            capture_started=time.monotonic()
            viewpoint=args.get('viewpoint')
            if viewpoint and viewpoint!='current':
                if self.settings.execution_mode!='live':
                    raise RuntimeError('Preview mode: head movement is disabled; use the current view')
                status=self.bridge.status();context=run.get('control_context') or {}
                if status.get('camera_epoch')!=run.get('camera_epoch') or context.get('control_session')!=(status.get('shared_control') or {}).get('control_session'):
                    raise RuntimeError('Camera/control changed while planning; head view cancelled')
                frame,metadata=self.bridge.capture_view(viewpoint,cancel)
            else:
                frame,metadata=self.bridge.take_frame()
            folder.mkdir(parents=True,exist_ok=True)
            image_path=folder/'camera.jpg';image_path.write_bytes(frame)
            run['image']={**metadata,'sha256':hashlib.sha256(frame).hexdigest()}
            run['timings']['capture_s']=round(time.monotonic()-capture_started,4)
            cosmos_started=time.monotonic()
            result=self.analyzer.analyze(image_path,args['question'],folder,cancel)
            if metadata.get('head_view'):
                result={**result,'head_view':metadata['head_view'],'viewpoint':metadata['viewpoint']}
            run['timings']['cosmos_s']=round(time.monotonic()-cosmos_started,4)
            run['result']=result;run['response']=result['answer'];run['status']='complete'
        else:
            action=args['action'];run['action']=args
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped; pending command cancelled')
                if action != 'stop':
                    if time.monotonic()-self.last_viewer>4:raise RuntimeError('Dashboard disconnected; movement cancelled')
                    status=self.bridge.status()
                    if not status.get('camera_live'):raise RuntimeError('Live camera unavailable; movement was not started')
                    if status.get('camera_epoch')!=run.get('camera_epoch'):raise RuntimeError('Camera connection changed; send a new request')
                run['status']='executing';self.save(run)
                # Send while holding the cancellation lock, but wait outside it.
                context=run.get('control_context') or {}
                future=self.bridge.begin(action,args.get('seconds'),**({'control':context} if action != 'stop' and context.get('control_session') else {}))
            controller_started=time.monotonic()
            result=self.bridge.finish(future,self.settings.lease_preparation_seconds+(args.get('seconds') or 0)+5)
            run['timings']['robot_s']=round(time.monotonic()-controller_started,4)
            run['result']=result
            run['response']=result_message(action,result,args.get('steps',0));run['status']='complete'
        # Keep detailed trajectories in the audit log, not the model context.
        evidence={k:v for k,v in run.get('result',{}).items() if k in {
            'accepted','action','posture','seconds','stop_verified','walking_policy_observed',
            'exact_steps_verified','direction_verified','movement_feedback','warnings',
            'answer','distance_m','source_image_sha256','truncated','viewpoint','head_view'}}
        return {'ok':True,'summary':run.get('response'),**evidence}

    def _turn(self,key,generation):
        run=self.runs[key]
        started=time.monotonic();run['timings']={}
        try:
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped before model execution')
                cancel=self.cancel
            folder=self.path/(key+'-artifacts')
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped before conversation planning')
                self.conversation.control_context(run.get('control_context'))
            seen=set();physical_failed=False;terminal_failure=None
            turn_deadline=started+self.settings.agent_timeout_seconds
            def dispatch(name,args):
                nonlocal physical_failed,terminal_failure
                physical=(name in {'robot_action','play_sound'} and (not isinstance(args,dict) or args.get('action')!='stop')
                          or name=='inspect_scene' and isinstance(args,dict) and args.get('viewpoint') not in (None,'current'))
                event={'name':name,'arguments':copy.deepcopy(args),'started_at':time.time()}
                with self.lock:
                    if self.generation!=generation or cancel.is_set():
                        raise RuntimeError('Request cancelled; no further tools can run')
                    run.setdefault('tool_events',[]).append(event);self.save(run)
                try:
                    # A resource failure cannot be repaired by rephrasing the
                    # same request. Keep the latch in the executor, not a prompt.
                    if terminal_failure is not None:
                        raise CosmosLowMemory(terminal_failure)
                    normalized=validate_tool(name,args,self.settings)
                    if name=='robot_action' and 'seconds' in normalized and normalized['seconds']+self.settings.lease_preparation_seconds>turn_deadline-time.monotonic():
                        raise ValueError('Requested duration exceeds the remaining agent run budget; no movement started')
                    signature=json.dumps([name,normalized],sort_keys=True)
                    if physical and (physical_failed or signature in seen):
                        raise RuntimeError('Physical action already attempted or failed; send a new request before repeating it')
                    if physical:seen.add(signature)
                    result = self._execute_tool(name, normalized, run, generation,
                                                folder / f'tool-{len(run["tool_events"])}', cancel)
                except Exception as exc:
                    if physical:physical_failed=True
                    result={'ok':False,'error':str(exc),'retry_physical_action':False}
                    if isinstance(exc,CosmosLowMemory):
                        terminal_failure=str(exc)
                        result.update(error_code='resource_exhausted',retryable=False,terminal=True)
                    if getattr(exc,'control_result',None) is not None:
                        event['control_result']=exc.control_result
                        result['stop_verified']=exc.control_result.get('stop_verified',False)
                with self.lock:
                    event.update(result=result,elapsed_seconds=round(time.time()-event['started_at'],4))
                    run['status']='thinking';self.save(run)
                return result
            decision=self.planner(run['message'],self.conversation.context(),folder/'planner',cancel,tool_handler=dispatch)
            run['timings']['llm_hermes_s']=round(time.monotonic()-started,4)
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped; pending command cancelled')
            run['hermes']=decision
            if terminal_failure is not None:raise RuntimeError(terminal_failure)
            if not decision.get('ok'):raise RuntimeError(decision.get('error','Hermes failed'))
            run['response']=decision.get('response') or 'Oh, I lost my train of thought.'
            run['status']='failed' if physical_failed else 'complete'
            if physical_failed:
                errors=[e['result']['error'] for e in run.get('tool_events',[]) if not e.get('result',{}).get('ok')]
                run['error']='; '.join(dict.fromkeys(errors))
                run['response']=FAILED_REPLY
                run['reply_source']='controller'
            with self.lock:
                if self.generation!=generation:raise RuntimeError('Stopped; conversation update cancelled')
                history=decision.get('messages',[])
                if physical_failed and history and history[-1].get('role')=='assistant':
                    history[-1]={**history[-1],'content':run['error']}
                self.conversation.update(history)
        except Exception as exc:
            with self.lock:
                if getattr(exc,'control_result',None) is not None:run['result']=exc.control_result
                run['status']='cancelled' if self.generation!=generation else 'failed'
                run['response']=CANCELLED_REPLY if run['status']=='cancelled' else FAILED_REPLY
                run['error']=str(exc)[-1200:];run['reply_source']='controller'
                if self.generation==generation:
                    self.conversation.update(self.conversation.context()['history']+[
                        {'role':'user','content':run['message']},
                        {'role':'assistant','content':'Request failed: '+run['error'][-700:]+'. No automatic retry will occur.'}])
            # Native cleanup is lease-scoped; the robot also expires bounded leases.
            # An unscoped Stop here could interrupt a human who took over while
            # the old request was timing out. Only an explicit user Stop is global.
        finally:
            with self.lock:
                run['timings']['total_s']=round(time.monotonic()-started,4)
                if self.generation!=generation and run.get('status')=='complete':
                    run.update(status='cancelled', response=CANCELLED_REPLY, reply_source='controller')
                self.messages.append(self._assistant_message(run))
                self.save(run);self.active=None

    def reset_scene_and_chat(self, chat_id):
        with self.lock:
            if not self.scene_reset_launcher:
                raise ValueError('Scene reset is unavailable')
            if self.resetting_scene or self.closing or chat_id != self.conversation.chat_id:
                raise BusyError('The demo is already resetting or the chat has changed. Refresh the dashboard.')
            self.resetting_scene = True
            active = self.active
        try:
            if active:
                try:
                    self.stop()
                except (OSError, RuntimeError, TimeoutError):
                    # Stop invalidates the pending request even when the simulator is offline.
                    pass
                deadline = time.monotonic() + self.settings.agent_timeout_seconds + 5
                while self.active:
                    if time.monotonic() >= deadline:
                        raise BusyError('The previous request is still ending. Try reset again once it has stopped.')
                    time.sleep(.1)
            job = subprocess.run([sys.executable, self.scene_reset_launcher, '--reset-scene'],
                                 capture_output=True, text=True, timeout=720)
            if job.returncode:
                detail = (job.stderr or job.stdout).strip().splitlines()
                raise RuntimeError(detail[-1] if detail else 'Isaac Sim could not reset the scene')
            return self.reset_chat(after_scene_reset=True)
        except subprocess.TimeoutExpired:
            raise RuntimeError('Isaac Sim timed out during reset. Check the simulator and try again.') from None
        finally:
            with self.lock:
                self.resetting_scene = False

    def reset_chat(self, *, after_scene_reset=False):
        with self.lock:
            if self.active or self.closing or (self.resetting_scene and not after_scene_reset):
                raise BusyError('Wait for the current request to finish, or press Stop first.')
            self.conversation.reset()
            self.messages=[]
            return {'ok':True,'chat_id':self.conversation.chat_id}

    def stop(self):
        with self.lock:
            chat_id=self.conversation.chat_id
            self.generation+=1
            self.cancel.set()
            run = self.runs.get(self.active)
            if run and run.get('status') in {'thinking', 'executing'} and not run.get('history_cancelled'):
                completed = ' '.join(step['response'] for step in run.get('action_results', []))
                self.conversation.append_turn(run['message'],
                    (completed + ' ' if completed else '') +
                    'Remaining request interrupted by Stop. Completion is not confirmed; do not resume or retry it '
                    'without a new explicit action request.')
                run['history_cancelled'] = True
            self.conversation.cancel('Stopped by user. Previous unfinished actions are cancelled.')
            if hasattr(self.bridge,'camera'):self.bridge.camera.cancel()
            future=self.bridge.begin('stop')
        try:
            result = self.bridge.finish(future, 7)
        except Exception as exc:
            with self.lock:
                self._record_operator_stop(run, {'stop_verified': False, 'status': 'unverified', 'error': str(exc)})
            raise
        with self.lock:
            self._record_operator_stop(run, result)
            # A supervised run reports its own cancellation and stores the stop proof.
            summarized = SIMULATION and run and run.get('selected_action') and run.get('history_cancelled')
            if chat_id == self.conversation.chat_id and not summarized:
                result_message('stop', result)  # Require verified zero velocity.
                self.messages.append({'id': uuid.uuid4().hex, 'role': 'assistant',
                                      'text': motion_reply('stop', result), 'status': 'complete',
                                      'tool': {'name': 'robot_action', 'arguments': {'action': 'stop'}},
                                      'result': result})
        return result

    def _record_operator_stop(self, run, result):
        if not run:
            return
        run['operator_stop'] = copy.deepcopy(result)
        if run.get('tool_events'):
            run['tool_events'][-1].setdefault('result', {})['operator_stop'] = copy.deepcopy(result)
        for message in self.messages:
            if message['id'] == run['id'] + 'a':
                message['operator_stop'] = copy.deepcopy(result)
        self.save(run)

    def close(self):
        with self.lock:self.closing=True
        try:self.stop()
        except Exception:pass
        self.planner.close();self.analyzer.close()
        self.bridge.close()
