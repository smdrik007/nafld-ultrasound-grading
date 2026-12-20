"""Box the liver, gallbladder and vessels on each cleaned scan, in the browser (local only).

Usage: python src/mark_regions.py DATA_DIR [PORT]   e.g. data/own_v2, then open http://localhost:8765
Reads DATA_DIR/metadata.csv (image_file column); writes DATA_DIR/regions.csv
(image_file, region, x0, y0, x1, y1 in original pixels; region "none" = image checked, nothing to mark).
Grades are not shown, so marking stays blind to them. Standard library only.
"""
import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FIELDS = ["image_file", "region", "x0", "y0", "x1", "y1"]
REGIONS = ("liver", "gallbladder", "vessel", "none")


def load_regions(path):
    out = {}
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["image_file"], []).append(
                    {"region": r["region"], **{k: int(r[k]) for k in FIELDS[2:]}})
    return out


def save_regions(path, regions):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for img in sorted(regions):
            for b in regions[img]:
                w.writerow({"image_file": img, **b})
    os.replace(tmp, path)  # a crash mid-write never loses earlier marks


def clean_boxes(boxes, w_max=10000):
    out = []
    for b in boxes:
        if b.get("region") not in REGIONS:
            raise ValueError(f"bad region {b.get('region')!r}")
        x0, y0, x1, y1 = (max(0, min(w_max, int(b[k]))) for k in FIELDS[2:])
        out.append({"region": b["region"], "x0": min(x0, x1), "y0": min(y0, y1), "x1": max(x0, x1), "y1": max(y0, y1)})
    return out


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Mark regions</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif;display:flex}
#side{width:270px;flex:none;padding:12px;box-sizing:border-box}#side b{color:#fff}canvas{cursor:crosshair}
.k{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:middle}
button{margin:2px 0;width:100%}</style>
<div id="side"><div id="pos"></div><p id="name"></p>
<p>Drawing: <b id="cur"></b></p>
<p><span class="k" style="background:#3c3"></span>1 liver: plain liver tissue, no vessels<br>
<span class="k" style="background:#fc0"></span>2 gallbladder<br>
<span class="k" style="background:#3cf"></span>3 vessel (one box each)</p>
<p>Drag to draw. Right-click a box to delete. Z undo.<br>N / &rarr; save + next, P / &larr; previous.<br>
X: nothing to mark here (not liver / unusable).</p>
<button onclick="go(1)">Save + next (N)</button><button onclick="nextUnmarked()">Next unmarked</button>
<p id="msg"></p></div><canvas id="c"></canvas>
<script>
const C={liver:"#3c3",gallbladder:"#fc0",vessel:"#3cf"},cv=document.getElementById("c"),g=cv.getContext("2d");
let L=[],R={},i=0,boxes=[],cur="liver",img=new Image(),s=1,drag=null;
fetch("/list").then(r=>r.json()).then(d=>{L=d.images;R=d.regions;nextUnmarked(true)});
function show(){const f=L[i];boxes=(R[f]||[]).filter(b=>b.region!="none").map(b=>({...b}));
 img.onload=fit;
 img.src="/img/"+encodeURI(f);document.getElementById("name").textContent=f;
 document.getElementById("pos").textContent=`${i+1} / ${L.length}   marked ${Object.keys(R).length}`;
 document.getElementById("cur").textContent=cur;}
function fit(){s=Math.min((innerHeight-10)/img.height,(innerWidth-290)/img.width);cv.width=img.width*s;cv.height=img.height*s;draw()}
onresize=()=>img.complete&&img.width&&fit();
function draw(){g.drawImage(img,0,0,cv.width,cv.height);g.lineWidth=2;
 for(const b of boxes.concat(drag?[drag]:[])){g.strokeStyle=C[b.region];g.strokeRect(b.x0*s,b.y0*s,(b.x1-b.x0)*s,(b.y1-b.y0)*s)}}
function save(none){const f=L[i],bx=none?[{region:"none",x0:0,y0:0,x1:0,y1:0}]:boxes;
 return fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image_file:f,boxes:bx})}).then(r=>{
  if(!r.ok)throw r.statusText;R[f]=bx;document.getElementById("msg").textContent="saved "+f})
  .catch(e=>{document.getElementById("msg").textContent="SAVE FAILED: "+e;throw e})}
function go(d){(boxes.length?save():Promise.resolve()).then(()=>{i=Math.max(0,Math.min(L.length-1,i+d));show()})}
function nextUnmarked(first){(first||!boxes.length?Promise.resolve():save()).then(()=>{
 const j=L.findIndex((f,k)=>k>=(first?0:i+1)&&!R[f]);i=j<0?i:j;show()})}
const pt=e=>{const r=cv.getBoundingClientRect();return[Math.round((e.clientX-r.left)/s),Math.round((e.clientY-r.top)/s)]};
cv.onmousedown=e=>{if(e.button)return;const[x,y]=pt(e);drag={region:cur,x0:x,y0:y,x1:x,y1:y}};
cv.onmousemove=e=>{if(!drag)return;[drag.x1,drag.y1]=pt(e);draw()};
cv.onmouseup=e=>{if(!drag)return;const b=drag;drag=null;
 if(Math.abs(b.x1-b.x0)>3&&Math.abs(b.y1-b.y0)>3){[b.x0,b.x1]=[Math.min(b.x0,b.x1),Math.max(b.x0,b.x1)];
  [b.y0,b.y1]=[Math.min(b.y0,b.y1),Math.max(b.y0,b.y1)];boxes.push(b)}draw()};
cv.oncontextmenu=e=>{e.preventDefault();const[x,y]=pt(e);
 const k=boxes.map((b,k)=>[b,k]).reverse().find(([b])=>x>=b.x0&&x<=b.x1&&y>=b.y0&&y<=b.y1);if(k){boxes.splice(k[1],1);draw()}};
onkeydown=e=>{const k=e.key.toLowerCase();
 if(k=="1")cur="liver";else if(k=="2")cur="gallbladder";else if(k=="3")cur="vessel";
 else if(k=="z"){boxes.pop();draw()}else if(k=="n"||k=="arrowright")go(1);else if(k=="p"||k=="arrowleft")go(-1);
 else if(k=="x")save(true).then(()=>{i=Math.min(L.length-1,i+1);show()});
 document.getElementById("cur").textContent=cur};
</script>"""


def make_handler(root):
    root = root.resolve()
    images = [r["image_file"] for r in csv.DictReader(open(root / "metadata.csv", newline=""))]
    out = root / "regions.csv"
    regions = load_regions(out)

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/list":
                return self.send(200, json.dumps({"images": images, "regions": regions}).encode())
            if self.path.startswith("/img/"):
                from urllib.parse import unquote
                p = (root / unquote(self.path[5:])).resolve()
                if p.is_relative_to(root / "img") and p.is_file():  # nothing outside the image folder is served
                    return self.send(200, p.read_bytes(), "image/png")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/save":
                return self.send(404, b"not found", "text/plain")
            if self.headers.get("Content-Type") != "application/json":  # forces a CORS preflight, so other sites can't post here
                return self.send(415, b"json only", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if d["image_file"] not in images:
                    raise ValueError("unknown image")
                regions[d["image_file"]] = clean_boxes(d["boxes"])
                save_regions(out, regions)
            except (ValueError, KeyError, TypeError) as e:
                return self.send(400, str(e).encode(), "text/plain")
            self.send(200, b"{}")

        def log_message(self, *a):
            pass

    return H


def main(data_dir, port="8765"):
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(Path(data_dir)))  # localhost only
    print(f"open http://localhost:{port}  (Ctrl+C to stop; marks are saved to {data_dir}/regions.csv)")
    srv.serve_forever()


def _selftest():
    import tempfile, threading, urllib.request
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "img" / "P1").mkdir(parents=True)
        (t / "img" / "P1" / "a.png").write_bytes(b"\x89PNG fake")
        (t / "secret.txt").write_text("x")
        (t / "metadata.csv").write_text("patient_id,image_file,us_grade\nP1,img/P1/a.png,1\n")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(t))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        u = f"http://127.0.0.1:{srv.server_address[1]}"
        post = lambda body: urllib.request.urlopen(urllib.request.Request(u + "/save", json.dumps(body).encode(), {"Content-Type": "application/json"}))
        post({"image_file": "img/P1/a.png", "boxes": [{"region": "liver", "x0": 50, "y0": 60, "x1": 10, "y1": 20}]})
        assert load_regions(t / "regions.csv") == {"img/P1/a.png": [{"region": "liver", "x0": 10, "y0": 20, "x1": 50, "y1": 60}]}
        assert json.loads(urllib.request.urlopen(u + "/list").read())["regions"]["img/P1/a.png"][0]["x1"] == 50
        assert urllib.request.urlopen(u + "/img/img/P1/a.png").read().startswith(b"\x89PNG")
        for bad in ["/img/../secret.txt", "/img/secret.txt", "/img/%2e%2e/secret.txt"]:
            try:
                urllib.request.urlopen(u + bad); raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
        for bad in [{"image_file": "img/x.png", "boxes": []}, {"image_file": "img/P1/a.png", "boxes": [{"region": "kidney", "x0": 0, "y0": 0, "x1": 1, "y1": 1}]}]:
            try:
                post(bad); raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 400
        srv.shutdown()
    print("mark_regions self-check ok")


if __name__ == "__main__":
    _selftest() if sys.argv[1:] == ["--selftest"] else main(*sys.argv[1:])
