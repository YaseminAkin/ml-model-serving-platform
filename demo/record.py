"""Record the README screenshot and portfolio demo from the running stack.

    python demo/record.py run       # drives the real system, saves raw material
    python demo/record.py compose   # turns it into demo.mp4 (needs ffmpeg)

Start the stack first with SHADOW_ENABLED=true and DRIFT_CHECK_INTERVAL_SECONDS=60.
"""
import base64, json, os, random, shutil, subprocess, sys, threading, time, urllib.parse, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

API = os.environ.get("API", "http://localhost:8000")
GRAFANA = os.environ.get("GRAFANA", "http://localhost:3000")
OUT = Path(os.environ.get("OUT", "demo/out")); FRAMES = OUT / "frames"
SPEED = float(os.environ.get("SPEED", "1"))  # <1 shortens the traffic phases for a dry run
V1, V2 = "distilbert-base-uncased-finetuned-sst-2-english", "lvwerra/distilbert-imdb"
TEXT = "This restaurant exceeded my expectations."
FPS = 12.5

def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"X-API-Key": "dev", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))

SUBJECTS = ["The product", "This film", "The service", "Customer support", "The new update", "The delivery", "This restaurant", "The battery life", "The app", "Our hotel room"]
VERDICTS = ["was fantastic", "was a complete waste of money", "exceeded my expectations", "was disappointing", "works exactly as described", "broke after two days", "is worth every penny", "was painfully slow", "made my week", "could have been better"]
POOL = [f"{s} {v}." for s in SUBJECTS for v in VERDICTS]
TR_S = ["Ürün", "Bu film", "Hizmet", "Müşteri desteği", "Yeni güncelleme", "Teslimat", "Bu restoran", "Pil ömrü", "Uygulama", "Otel odamız"]
TR_V = ["harikaydı", "tam bir para israfıydı", "beklentilerimi aştı", "hayal kırıklığıydı", "tam anlatıldığı gibi çalışıyor", "iki gün sonra bozuldu", "her kuruşuna değer", "çok yavaştı", "haftamı güzelleştirdi", "daha iyi olabilirdi"]
TR = [f"{s} {v}." for s in TR_S for v in TR_V]

class Traffic:
    """50 polite callers, 80% repeated texts, the same mix as tests/load_test.py."""
    def __init__(self): self.pool, self.stop, self.sent, self.failed = POOL, False, 0, 0
    def user(self):
        while not self.stop:
            t = random.choice(self.pool)
            if random.random() < 0.2: t = f"{t} (order {random.getrandbits(32):08x})"
            try: call("POST", "/predict", {"text": t}); self.sent += 1
            except Exception: self.failed += 1
            time.sleep(random.uniform(0.5, 1.5))
    def start(self, n=50):
        for _ in range(n): threading.Thread(target=self.user, daemon=True).start()

class Film:
    def __init__(self, page): self.page, self.n = page, 0
    def frame(self, count=1):
        first = FRAMES / f"{self.n:05d}.jpg"; self.page.screenshot(path=first, type="jpeg", quality=93); self.n += 1
        for _ in range(count - 1): shutil.copy(first, FRAMES / f"{self.n:05d}.jpg"); self.n += 1
    def hold(self, seconds): self.frame(max(1, round(seconds * FPS)))
    def caption(self, text):
        self.page.evaluate("""t => { let c = document.getElementById('cap'); if (!c) { c = document.createElement('div'); c.id = 'cap'; document.body.append(c);
          c.style.cssText = 'position:fixed;left:50%;bottom:36px;transform:translateX(-50%);background:#0c47db;color:#fff;font:600 24px Geist,Inter,Helvetica,Arial,sans-serif;padding:15px 30px;z-index:99999;white-space:nowrap'; } c.textContent = t; }""", text)

def scroll(film, selector, offset, steps=10):
    page = film.page
    target = page.evaluate("([s,o]) => { const e=[...document.querySelectorAll(s)].pop(); return Math.max(0, e.getBoundingClientRect().top + scrollY - o) }", [selector, offset])
    start = page.evaluate("scrollY")
    for i in range(1, steps + 1):
        k = i / steps; k = k * k * (3 - 2 * k)
        page.evaluate("y => scrollTo(0, y)", start + (target - start) * k); film.frame()

def swagger(film, op, fill):
    page = film.page
    page.goto(API + "/docs"); page.add_style_tag(content=".topbar,.information-container{display:none!important} body{zoom:1.35} .opblock-summary-control:focus{outline:0}")
    block = page.locator(f"#{op}"); block.locator(".opblock-summary-control").click()
    block.get_by_role("button", name="Try it out").click(); fill(block)
    return block

def run():
    OUT.mkdir(parents=True, exist_ok=True); shutil.rmtree(FRAMES, ignore_errors=True); FRAMES.mkdir()
    ids = {v: call("POST", "/models", {"name": "sentiment", "version": v, "path": p})["id"] for v, p in (("v1", V1), ("v2", V2))}
    call("PUT", f"/models/{ids['v1']}/promote"); call("PUT", f"/models/{ids['v2']}/shadow")
    call("POST", "/predict", {"text": "warm up"}); time.sleep(3)
    ops = {}
    for path, methods in json.load(urllib.request.urlopen(API + "/openapi.json"))["paths"].items():
        for m, o in methods.items(): ops[m, path] = f"operations-default-{o['operationId']}"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROME") or None)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        if os.environ.get("SWAGGER_DIST"):  # offline dry run
            page.route("**/cdn.jsdelivr.net/**", lambda r: r.fulfill(path=os.path.join(os.environ["SWAGGER_DIST"], r.request.url.rsplit("/", 1)[1])))
        film = Film(page)
        b = swagger(film, ops["post", "/predict"], lambda b: (b.locator("input").first.fill("dev"), b.locator("textarea").fill("")))
        film.caption("A new text goes to the live model, v1"); page.evaluate("scrollTo(0, 0)"); film.hold(0.6)
        full = json.dumps({"text": TEXT}); area = b.locator("textarea")
        for i in range(2, len(full) + 1, 2): area.fill(full[:i]); film.frame()
        area.fill(full); film.hold(0.5)
        b.get_by_role("button", name="Execute").click(); b.locator(".live-responses-table .response-col_description pre").first.wait_for()
        time.sleep(0.4); scroll(film, ".live-responses-table", 60); film.hold(2.4)
        first = b.locator(".live-responses-table pre").first.inner_text()
        film.caption("The same text again comes from the cache"); film.hold(0.5)
        b.get_by_role("button", name="Execute").click()
        page.wait_for_function("() => [...document.querySelectorAll('.live-responses-table pre')].some(e => /cached\\\"?: true/.test(e.innerText))"); time.sleep(0.4)
        scroll(film, ".live-responses-table", 60, 2); film.hold(2.4)
        second = b.locator(".live-responses-table pre").first.inner_text()
        deadline = time.time() + 30
        while not any(r["text"] == TEXT for r in call("GET", "/eval/predictions?version=v2")) and time.time() < deadline: time.sleep(1)
        time.sleep(7)  # let the eval worker score it
        def fill(b):
            b.locator("tr[data-param-name='version'] input").fill("v2"); b.locator("tr[data-param-name='limit'] input").fill("1"); b.locator("tr[data-param-name='x-api-key'] input").fill("dev")
        b = swagger(film, ops["get", "/eval/predictions"], fill)
        b.get_by_role("button", name="Execute").click(); b.locator(".live-responses-table pre").first.wait_for(); time.sleep(0.4)
        film.caption("In shadow mode v2 reads the same praise as negative. No caller sees it"); scroll(film, ".live-responses-table", 60, 1); film.hold(3.4)
        shadow = b.locator(".live-responses-table pre").first.inner_text()
        print(first, second, shadow, sep="\n")
        assert json.loads(first)["label"] == "POSITIVE" and json.loads(shadow)[0]["label"] == "NEGATIVE", "caption would be wrong"

        load = Traffic(); start = time.time(); load.start(); time.sleep(150 * SPEED)
        eng = {v: {r["text"]: r for r in call("GET", f"/eval/predictions?version={v}&limit=5000")} for v in ("v1", "v2")}
        call("PUT", f"/models/{ids['v2']}/promote"); time.sleep(100 * SPEED)
        load.pool = TR; turkish = time.time(); time.sleep(130 * SPEED)
        end = time.time(); load.stop = True; time.sleep(20 * SPEED)
        both = eng["v1"].keys() & eng["v2"].keys(); differ = sorted(t for t in both if eng["v1"][t]["label"] != eng["v2"][t]["label"])
        mean = lambda v: sum(eng[v][t]["score"] for t in both) / max(1, len(both))
        q = lambda e: json.load(urllib.request.urlopen(f"http://localhost:9090/api/v1/query?query={urllib.parse.quote(e)}"))["data"]["result"] if not os.environ.get("DRY") else None
        facts = {"answers": [json.loads(first), json.loads(second), json.loads(shadow)], "requests": load.sent, "failed": load.failed,
                 "seen_by_both": len(both), "disagree": len(differ), "disagree_examples": [(t, eng["v1"][t]["label"], eng["v2"][t]["label"]) for t in differ if "(order" not in t],
                 "pool_seen_by_both": sum(t in both for t in POOL), "pool_disagree": sum(t in differ for t in POOL),
                 "mean_score": {v: mean(v) for v in ("v1", "v2")}, "alerts": call("GET", "/alerts"), "summary": call("GET", "/eval/summary"),
                 "shadow_dropped": q("shadow_dropped_total"), "turkish_after_s": turkish - start, "seconds": end - start}
        (OUT / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
        if not os.environ.get("DRY"):
            g = browser.new_page(viewport={"width": 1440, "height": 715}, device_scale_factor=2, color_scheme="light", timezone_id="Europe/London")
            g.goto(f"{GRAFANA}/d/ml-serving-platform?kiosk&theme=light&from={int((start-15)*1000)}&to={int((end+10)*1000)}", wait_until="networkidle")
            time.sleep(12); g.screenshot(path=OUT / "grafana.jpg", type="jpeg", quality=92)
            boxes = {}
            for name in ("Requests/sec by model version", "Drift alerts"):
                el = g.locator("section[data-testid*='Panel header'], [data-viz-panel-key]").filter(has_text=name).last
                try: boxes[name] = el.bounding_box(timeout=4000)
                except Exception as exc: print("no box", name, exc)
            (OUT / "boxes.json").write_text(json.dumps(boxes))
        browser.close()

def compose():
    """The dashboard part: one high-resolution capture, panned and zoomed."""
    boxes = json.loads((OUT / "boxes.json").read_text()); W, H, top = 1440, 715, 40
    whole = (0, 0, W, H)
    def view(name, default):
        b = boxes.get(name); return (b["x"], b["y"], b["width"], b["height"]) if b and b["width"] < W * 0.7 else default
    traffic = view("Requests/sec by model version", (10, 60, 710, 300)); alerts = view("Drift alerts", (720, 365, 710, 300))
    img = base64.b64encode((OUT / "grafana.jpg").read_bytes()).decode()
    with sync_playwright() as pw:
        page = pw.chromium.launch(executable_path=os.environ.get("CHROME") or None).new_page(viewport={"width": 1440, "height": 900})
        page.set_content(f"<body style='margin:0;overflow:hidden;background:#fafafa'><img id=g style='position:absolute;left:0;top:0;width:{W}px;transform-origin:0 0' src='data:image/jpeg;base64,{img}'></body>")
        page.wait_for_function("() => document.getElementById('g').complete")
        film = Film(page); film.n = len(list(FRAMES.glob("*.jpg")))
        def place(v):
            x, y, w, h = v; s = min(W / w, 800 / h) * (1 if v == whole else 0.96)
            return s, (W - w * s) / 2 - x * s, (820 - h * s) / 2 - y * s
        def show(p): page.evaluate("([s,x,y]) => document.getElementById('g').style.transform = `translate(${x}px,${y}px) scale(${s})`", list(p))
        def move(a, b, steps=12):
            for i in range(1, steps + 1):
                k = i / steps; k = k * k * (3 - 2 * k); show([m + (n - m) * k for m, n in zip(a, b)]); film.frame()
        o, t, d = place(whole), place(traffic), place(alerts)
        show(o); film.caption("Every request ends up on one Grafana dashboard"); film.hold(2.4)
        film.caption("One API call moves traffic from v1 to v2"); move(o, t); film.hold(3.2)
        film.caption(os.environ.get("LAST", "Then the reviews switch to Turkish, and drift is flagged")); move(t, d, 16); film.hold(3.4); move(d, o); film.hold(1.6)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", FRAMES / "%05d.jpg", "-r", "25", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT / "demo.mp4"], check=True)

{"run": run, "compose": compose}[sys.argv[1]]()
