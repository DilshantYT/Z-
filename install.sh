#!/bin/bash
# --------------------------------------------
# Object + Human Detection Project Installer
# Works in: GitHub Codespaces, Ubuntu, or Termux
# Author: Dilshant Kumar
# --------------------------------------------

echo ""
echo "🚀 Starting installation of dependencies..."
echo "--------------------------------------------"
sleep 1

# Update system
echo "🔄 Updating system packages..."
if command -v apt > /dev/null; then
  sudo apt update -y && sudo apt upgrade -y
fi

# Python check
if ! command -v python3 &> /dev/null; then
  echo "🐍 Installing Python3..."
  sudo apt install python3 python3-pip -y
else
  echo "✅ Python3 already installed."
fi

# Install pip if missing
if ! command -v pip &> /dev/null; then
  echo "📦 Installing pip..."
  sudo apt install python3-pip -y
fi

# Virtual environment setup (optional)
if [ ! -d "venv" ]; then
  echo "🧱 Creating virtual environment..."
  python3 -m venv venv
fi

echo "📂 Activating virtual environment..."
source venv/bin/activate

# Install Python packages
echo "📦 Installing Python dependencies..."
pip install --upgrade pip setuptools wheel
pip install flask tensorflow tensorflow-hub opencv-python numpy

# Check for successful installs
echo ""
echo "✅ Verifying installation..."
python3 - <<'EOF'
try:
    import flask, cv2, tensorflow, tensorflow_hub, numpy
    print("✅ All modules installed successfully!")
except Exception as e:
    print("❌ Error importing modules:", e)
EOF

# Make sure server script exists
if [ ! -f "human_object_alarm.py" ]; then
cat << 'PYCODE' > human_object_alarm.py
from flask import Flask, render_template_string, Response, jsonify
import cv2, numpy as np, tensorflow_hub as hub, threading, time

app = Flask(__name__)
print("🔄 Loading TensorFlow model...")
detector = hub.load("https://tfhub.dev/tensorflow/efficientdet/lite2/detection/1")
print("✅ Model loaded successfully!")

LABELS = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
"traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog",
"horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag",
"tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat",
"baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup",
"fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot",
"hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table",
"toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
"toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
"hair drier","toothbrush"]

alarm_flag = {"active": False, "reason": ""}
lock = threading.Lock()
def set_alarm(state, reason=""):
    with lock:
        alarm_flag["active"] = state
        alarm_flag["reason"] = reason

HTML = """<!DOCTYPE html>
<html><head><title>Human/Object Detection</title>
<style>body{background:#0b1321;color:#e9eef6;font-family:Arial;text-align:center;}
h2{color:#37e06f;}#alarm{display:none;background:red;color:white;padding:10px;font-weight:bold;
border-radius:8px;margin:10px;}img{border-radius:10px;margin-top:10px;width:90%;}</style></head>
<body><h2>🚨 Human/Object Detection Alarm</h2>
<p>Shows Human confidence %. Other objects show only name.</p>
<div id="alarm">ALARM: Suspicious activity detected!</div>
<img src="/video_feed" id="feed"><script>
let ctx=null;const alarmBox=document.getElementById('alarm');
function beep(){try{if(!ctx)ctx=new(window.AudioContext||window.webkitAudioContext)();
const o=ctx.createOscillator();const g=ctx.createGain();o.type='sine';o.connect(g);
g.connect(ctx.destination);o.frequency.value=1000;g.gain.value=0.1;o.start();o.stop(ctx.currentTime+0.3);}catch(e){console.log('beep fail',e);}}
async function poll(){try{const r=await fetch('/alarm');const j=await r.json();
if(j.active){alarmBox.style.display='block';alarmBox.innerText='ALARM: '+j.reason;
beep();setTimeout(beep,300);}else alarmBox.style.display='none';}catch{}setTimeout(poll,600);}poll();</script></body></html>"""

@app.route("/") 
def index(): return render_template_string(HTML)

@app.route("/alarm") 
def alarm(): 
    with lock: return jsonify(alarm_flag)

def gen_frames():
    cap=cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Camera not found.")
    print("🎥 Camera started. Detecting...")
    last_alarm=0
    while True:
        ret,frame=cap.read()
        if not ret: break
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        resized=cv2.resize(rgb,(512,512))
        result=detector(np.expand_dims(resized,0))
        boxes=result["detection_boxes"][0].numpy()
        classes=result["detection_classes"][0].numpy().astype(int)
        scores=result["detection_scores"][0].numpy()
        h,w,_=frame.shape
        alarm=False;reason=""
        for i,score in enumerate(scores):
            if score<0.5: continue
            cls=classes[i];ymin,xmin,ymax,xmax=boxes[i]
            x1,y1,x2,y2=int(xmin*w),int(ymin*h),int(xmax*w),int(ymax*h)
            if cls==1:
                conf=score*100
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3)
                cv2.putText(frame,f"Human: {conf:.1f}%",(x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
                if conf<40: alarm,reason=True,f"Low Human confidence {conf:.1f}%"
            else:
                label=LABELS[cls-1] if cls-1<len(LABELS) else f"obj{cls}"
                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,140,0),2)
                cv2.putText(frame,label,(x1,y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
                alarm,reason=True,f"Object detected: {label}"
        now=time.time()
        if alarm: last_alarm=now; set_alarm(True,reason)
        elif now-last_alarm>3: set_alarm(False,"")
        _,buf=cv2.imencode('.jpg',frame)
        yield(b'--frame\\r\\nContent-Type:image/jpeg\\r\\n\\r\\n'+buf.tobytes()+b'\\r\\n')

@app.route("/video_feed")
def video_feed(): return Response(gen_frames(),mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__=="__main__": app.run(host="0.0.0.0",port=5000,threaded=True)
PYCODE
fi

echo ""
echo "🎉 Installation complete!"
echo "--------------------------------------------"
echo "To start the detection server, run:"
echo "  source venv/bin/activate"
echo "  python3 human_object_alarm.py"
echo ""
echo "Then open http://localhost:5000 (or forwarded port on Codespaces) in your browser."
echo ""
