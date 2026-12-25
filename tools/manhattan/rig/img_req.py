# usage: img_req.py <port> <n_images> <png[,png2,...]> [max_tokens] — one OpenAI chat request with n images (cycling the list) + the operator's prompt;
# prints TTFT, total time, output tokens and the first 400 chars of the answer.
import base64, json, sys, time, urllib.request
port, n, png = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
mt = int(sys.argv[4]) if len(sys.argv) > 4 else 600
pngs = png.split(",")
b64s = [base64.b64encode(open(p, "rb").read()).decode() for p in pngs]
prompt = ("Extract all japanese sentences images show translation meaning japanese english translate, show meaning , "
          "you can know dialect it")
content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64s[i % len(b64s)]}} for i in range(n)]
content.append({"type": "text", "text": prompt})
body = {"model": "claude-opus-4-8", "messages": [{"role": "user", "content": content}], "max_tokens": mt,
        "temperature": 1.0, "top_p": 0.95, "stream": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); ttft = None; out = []; n_tok = 0
with urllib.request.urlopen(req, timeout=900) as r:
    for line in r:
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        try: d = json.loads(line[5:])
        except Exception: continue
        delta = (d.get("choices") or [{}])[0].get("delta", {})
        txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        if txt:
            if ttft is None: ttft = time.time() - t0
            out.append(txt); n_tok += 1
t = time.time() - t0
print(f"images={n} TTFT={ttft if ttft is None else round(ttft,2)} s total={t:.2f} s chunks={n_tok}")
print("ANSWER:", "".join(out)[:1500].replace("\n", " | "))
