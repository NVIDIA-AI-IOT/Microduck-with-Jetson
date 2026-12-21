# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand, single-use camera still from the authenticated local dashboard.

No video crosses this interface. One browser owns capture at a time. A request
must receive a new JPEG within two seconds; no cached image is ever substituted.
"""
import io
import math
import os
import re
import secrets
import threading
import time
from .. import config

MAX_JPEG_BYTES=512*1024

class BrowserCamera:
    def __init__(self,host,serial=None):
        # Pin identity through deployment settings, not one developer's duck.
        # Without a pin, the browser accepts only one identifiable producer.
        self.host=host;self.serial=serial or os.environ.get('DUCK_ROBOT_SERIAL') or None;self.changed=threading.Condition()
        self.owner=None;self.seen_at=0;self.frame_at=0;self.sequence=-1
        self.video={};self.fps=0;self.pending=None;self.closed=False;self.epoch=0
        self.signal='unverified'

    def _video_live(self):return bool(self.frame_at and time.monotonic()-self.frame_at<1 and time.monotonic()-self.seen_at<1)

    def _live(self):return self._video_live() and self.signal!='test_pattern'

    def status(self):
        with self.changed:
            live=self._live()
            return {'camera_live':live,'video_live':self._video_live(),
                    'camera_signal':self.signal if self._video_live() else 'unverified',
                    'camera_transport':'direct_browser_webrtc',
                    'camera_host':self.host,'camera_serial':self.serial,'camera_signal_port':config.SIGNAL_PORT,
                    'camera_simulation':config.SIMULATION,
                    'camera_client':self.owner,
                    'camera_epoch':self.epoch,
                    'frame_age_seconds':round(time.monotonic()-self.frame_at,3) if self.frame_at else None,
                    'frame_sequence':self.sequence,'video':self.video,'fps':self.fps if self._video_live() else 0}

    def poll(self,data):
        required={'client','live','sequence','age_ms','fps','width','height'}
        if not isinstance(data,dict) or not required<=set(data) or set(data)-required-{'signal'}:
            raise ValueError('Invalid camera heartbeat')
        signal=data.get('signal','unverified')
        if signal not in ('unverified','test_pattern'):raise ValueError('Invalid camera signal')
        client=data['client']
        if not isinstance(client,str) or not re.fullmatch('[a-f0-9]{32}',client):raise ValueError('Invalid camera client')
        if type(data['live']) is not bool or type(data['sequence']) is not int or not 0<=data['sequence']<2**53:
            raise ValueError('Invalid camera sequence')
        for key in ('age_ms','fps','width','height'):
            if type(data[key]) not in (int,float) or not math.isfinite(data[key]) or data[key]<0:raise ValueError('Invalid camera metric')
        if data['width']>4096 or data['height']>4096 or data['fps']>240:raise ValueError('Invalid video dimensions or rate')
        with self.changed:
            now=time.monotonic()
            was_live=self._live();previous_owner=self.owner
            if self.owner!=client:
                if not data['live'] or data['age_ms']>=250:return {'owner':False,'capture':None}
                # Test video still owns a transport. Do not let another viewer
                # steal it merely because it is unusable for image inspection.
                if self.owner and self._video_live():return {'owner':False,'capture':None}
                if self.pending:self.pending['error']='Camera browser changed';self.changed.notify_all()
                self.owner=client;self.sequence=-1;self.frame_at=0;self.signal='unverified'
            self.seen_at=now
            if data['live'] and data['sequence']>self.sequence and data['age_ms']<250:
                self.sequence=data['sequence'];self.frame_at=now-data['age_ms']/1000
                self.video={'width':data['width'],'height':data['height']};self.fps=data['fps']
                self.signal=signal
                if signal=='test_pattern' and self.pending:
                    self.pending['error']='Test video detected; a physical camera image is unavailable';self.changed.notify_all()
            if not data['live']:
                self.frame_at=0;self.signal='unverified'
                if self.pending:self.pending['error']='Live camera disconnected';self.changed.notify_all()
            # A recovered stream must never resurrect a command planned before loss.
            if was_live!=self._live() or self.owner!=previous_owner:self.epoch+=1
            capture=None
            if self.pending and not self.pending.get('data') and not self.pending.get('error'):
                capture={'id':self.pending['id'],'max_side':512}
            return {'owner':True,'capture':capture}

    def receive(self,key,client,data,age_ms,geometry=None):
        if not 4<=len(data)<=MAX_JPEG_BYTES or not data.startswith(b'\xff\xd8'):
            raise ValueError('Expected one bounded JPEG image')
        if not math.isfinite(age_ms) or not 0<=age_ms<250:raise ValueError('Camera frame is stale')
        with self.changed:
            pending=self.pending
            if not pending or pending['id']!=key or self.owner!=client or pending.get('data') or pending.get('error') or time.monotonic()>pending['deadline']:
                raise ValueError('Capture request expired or was already used')
            from PIL import Image
            if geometry is not None:
                if not isinstance(geometry,dict) or set(geometry)!={'rotation','raw_width','raw_height'}:
                    raise ValueError('Invalid camera geometry')
                if type(geometry['rotation']) is not int or geometry['rotation'] not in (0,90,180,270):raise ValueError('Invalid camera rotation')
                if any(type(geometry[k]) is not int or not 1<=geometry[k]<=4096 for k in ('raw_width','raw_height')):
                    raise ValueError('Invalid raw camera dimensions')
            with Image.open(io.BytesIO(data)) as picture:
                if picture.format!='JPEG' or not 1<=picture.width<=512 or not 1<=picture.height<=512:
                    raise ValueError('Camera still must fit within 512 pixels')
                if geometry is not None:
                    w,h=geometry['raw_width'],geometry['raw_height']
                    if geometry['rotation'] in (90,270):w,h=h,w
                    if abs(picture.width/picture.height-w/h)>.01:raise ValueError('Camera geometry does not match the JPEG')
                picture.verify()
            pending['data']=data
            pending['metadata']={'source':'MicroDuck WebRTC video via PC browser','camera_signal':self.signal,'sequence':self.sequence,
                                 'age_at_selection_s':round(age_ms/1000,4),'capture_id':key,
                                 'transport':'one_requested_jpeg','bytes_received':len(data),
                                 'camera_identity':{'host':self.host,'serial':self.serial,
                                     'simulation':config.SIMULATION,'signal_port':config.SIGNAL_PORT},
                                 'camera_epoch':self.epoch}
            if geometry is not None:pending['metadata']['geometry']=geometry.copy()
            self.changed.notify_all()

    def take_frame(self):
        with self.changed:
            if self._video_live() and self.signal=='test_pattern':
                raise RuntimeError('The duck is sending test video; a physical camera image is unavailable')
            if self.closed or not self._live():raise RuntimeError('A fresh live camera frame is unavailable; open the dashboard on your PC')
            if self.pending:raise RuntimeError('Another camera capture is pending')
            pending={'id':secrets.token_hex(16),'deadline':time.monotonic()+5}
            self.pending=pending
            try:
                self.changed.wait_for(lambda:pending.get('data') or pending.get('error') or self.closed,timeout=5)
                if pending.get('error'):raise RuntimeError(pending['error'])
                if self.closed or not pending.get('data'):raise RuntimeError('Fresh camera capture did not arrive; no saved image was used')
                return pending.pop('data'),pending['metadata']
            finally:self.pending=None

    def cancel(self):
        with self.changed:
            if self.pending:self.pending['error']='Camera capture cancelled'
            self.changed.notify_all()

    def close(self):
        with self.changed:self.closed=True;self.changed.notify_all()
