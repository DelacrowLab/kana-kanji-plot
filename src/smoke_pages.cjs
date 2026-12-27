// Optional browser acceptance test. Requires Playwright and its Chromium or WebKit.
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium, webkit} = require('playwright');

async function test() {
  const engine = process.argv[2] === 'webkit' ? webkit : chromium;
  const browser = await engine.launch({executablePath: process.env.TEST_BROWSER || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 320, height: 568}, isMobile: true, hasTouch: true});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (/^https?:/.test(request.url())) errors.push('Unexpected network request');
    });
    // Make the unavailable-font case deterministic, even on a Mac with both fonts.
    await page.addInitScript(() => {
      const load = FontFace.prototype.load;
      FontFace.prototype.load = function () {
        return this.family.startsWith('PlotDevice') ? Promise.reject(new Error('Unavailable')) : load.call(this);
      };
    });
    await page.goto(pathToFileURL(path.resolve(__dirname, '../dist/index.html')).href);
    const el = selector => page.locator(selector);
    const input = el('#character');
    const dots = el('#preview circle');
    const close = async () => {
      await el('#panel [data-close]').click();
      await el('#panel').waitFor({state: 'hidden'});
    };
    assert(await input.isVisible(), 'Input should be directly accessible on mobile');
    assert(!await el('figcaption').isVisible());
    await input.fill('筆順');
    assert.equal(await dots.count(), 48);
    for (const [width, height] of [[320, 568], [390, 844], [568, 320], [812, 375], [932, 430]]) {
      await page.setViewportSize({width, height});
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const save = el('[data-open=save]');
      const box = await save.boundingBox();
      assert(box.y >= 0 && box.y + box.height <= height + 1);
      const bar = await el('.mobile-actions').boundingBox();
      for (const target of ['.sheet', 'figcaption']) {
        const rect = await el(target).boundingBox();
        assert(rect.y + rect.height <= bar.y + 1 || rect.x + rect.width <= bar.x + 1,
               'Toolbar covers ' + target + ' at ' + width);
      }
      await save.click();
      assert(await el('#export-png').isEnabled());
      await close();
    }
    await el('[data-open=inspector]').click();
    await el('#plot-font').click();
    await el('#font-options [data-font=yu]').click();
    await el('#choose-file').waitFor();
    assert.equal(await dots.count(), 0);
    assert(await el('#export').isDisabled());
    await el('#plot-font').click();
    await el('#font-options [data-font=noto]').click();
    await el('[data-sheet=save]').click();
    await el('#transparent-paper').click();
    await el('[data-sheet=library]').click();
    assert.equal(await el('#library #character').inputValue(), '筆順');
    await el('[data-sheet=save]').click();
    assert(await el('#transparent-paper').isChecked());
    await page.setViewportSize({width: 1024, height: 760});
    await el('#panel').waitFor({state: 'hidden'});
    assert.equal(await input.inputValue(), '筆順');
    assert.equal(await dots.count(), 48);
    await page.setViewportSize({width: 375, height: 667});
    await el('#clear-character').click();
    assert.equal(await dots.count(), 0);
    assert(!await el('#prev').isVisible());
    await el('[data-open=library]').click();
    await el('#catalog button').first().click();
    await el('#panel').waitFor({state: 'hidden'});
    assert(await dots.count() > 0);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
test().catch(error => { console.error(error); process.exitCode = 1; });
