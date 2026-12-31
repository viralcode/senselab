from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox'])
 page=b.new_page(viewport={'width':1150,'height':950})
 page.on('pageerror',lambda e:print(e))
 page.goto(Path('PieceByPiece.html').resolve().as_uri())
 def show():
  print(page.locator('#answer').inner_text(),page.locator('#scores').inner_text())
  assert page.evaluate("document.body.scrollWidth<=innerWidth")
 show()
 page.locator('#next').click()
 show()
 assert page.inner_text('#answer')=='1 blue triangle'
 page.screenshot(path='screen.png',full_page=True)
 page.locator('#all').click()
 show()
 assert '54 / 54' in page.inner_text('#scores')
 page.set_viewport_size({'width':375,'height':812})
 page.locator('#random').click()
 page.screenshot(path='mobile.png',full_page=True)
 show()
 page.locator('#reroll').click()
 show()
 page.locator('#reset').click()
 show()
 page.locator('summary').first.click()
 page.locator('#custom').click()
 show()
 assert page.inner_text('#type')=='Already taught'
 page.locator('#query select').first.select_option('3')
 assert page.inner_text('#answer')=='Needs a lesson'
 b.close()
