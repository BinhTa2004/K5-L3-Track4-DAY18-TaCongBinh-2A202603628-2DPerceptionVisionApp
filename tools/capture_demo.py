"""Optional real-browser smoke checks and screenshots. Start src.app first."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, write_json
from playwright.sync_api import sync_playwright, expect

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--url",default="http://127.0.0.1:8018")
    ap.add_argument("--output",type=Path,default=ROOT/"docs/demo")
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    checks={}
    errors=[]
    with sync_playwright() as p:
        # Explicit full Chromium also works with "playwright install chromium --no-shell".
        browser=p.chromium.launch(headless=True, executable_path=p.chromium.executable_path)
        context=browser.new_context(viewport={"width":1440,"height":1080},device_scale_factor=1)
        page=context.new_page()
        page.on("pageerror",lambda error: errors.append(str(error)))
        page.goto(args.url,wait_until="networkidle")
        expect(page.locator("#policy")).to_contain_text("80%")
        page.screenshot(path=str(args.output/"01-ready.png"),full_page=True)
        checks["ready_and_threshold"]=True

        page.locator("#examples").click()
        expect(page.locator(".card")).to_have_count(6)
        expect(page.locator("#count-review")).to_have_text("2")
        for name in ("circle","square","triangle","star"):
            expect(page.locator("#count-"+name)).to_have_text("1")
        page.screenshot(path=str(args.output/"02-results.png"),full_page=True)
        checks["six_examples_four_counted_two_review"]=True

        download_path=ROOT/"runs/ui-export.csv"
        download_path.parent.mkdir(exist_ok=True)
        with page.expect_download() as download:
            page.locator("#export").click()
        download.value.save_as(str(download_path))
        with download_path.open(newline="",encoding="utf-8-sig") as handle:
            rows=list(csv.DictReader(handle))
        assert len(rows)==6 and sum(r["accepted"]=="true" for r in rows)==4
        checks["csv_export_matches_decisions"]=True

        inputs=[str(ROOT/f"dataset/images/test/s34-{name}-00.png")
                for name in ("circle","square","triangle","star")]
        page.locator("#files").set_input_files(inputs)
        expect(page.locator(".card")).to_have_count(4)
        expect(page.locator("#count-review")).to_have_text("0")
        checks["multiple_file_upload"]=True

        page.locator("#clear").click()
        page.locator("#classify-drawing").click()
        expect(page.locator("#status")).to_contain_text("Ảnh gần như trống")
        checks["empty_canvas_rejected"]=True
        box=page.locator("#drawing").bounding_box()
        vertices=[(.5,.18),(.18,.82),(.82,.82),(.5,.18)]
        page.mouse.move(box["x"]+vertices[0][0]*box["width"],
                        box["y"]+vertices[0][1]*box["height"])
        page.mouse.down()
        for x,y in vertices[1:]:
            page.mouse.move(box["x"]+x*box["width"],box["y"]+y*box["height"],steps=20)
        page.mouse.up()
        page.locator("#classify-drawing").click()
        expect(page.locator(".card")).to_have_count(1)
        expect(page.locator("#status")).to_contain_text("Đã phân loại 1 ảnh")
        page.screenshot(path=str(args.output/"04-drawing.png"),full_page=True)
        checks["drawn_image_processed"]=True

        response=context.request.post(args.url+"/api/predict",data={"images":[]})
        assert response.status==400
        response=context.request.post(args.url+"/api/predict",
                                      data={"images":[{"data":"not valid base64","name":"bad"}]})
        assert response.status==400
        assert context.request.get(args.url+"/not-found").status==404
        checks["bad_inputs_return_errors"]=True

        page.set_viewport_size({"width":390,"height":844})
        page.goto(args.url,wait_until="networkidle")
        page.locator("#examples").click()
        expect(page.locator(".card")).to_have_count(6)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(args.output/"03-mobile.png"),full_page=True)
        checks["mobile_without_horizontal_overflow"]=True
        assert not errors,errors
        checks["no_javascript_exceptions"]=True
        browser.close()
    write_json(args.output/"browser-checks.json",{"checks":checks,"javascript_errors":errors,
               "browser":"Chromium via Playwright","url":args.url})
    print(json.dumps(checks,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
