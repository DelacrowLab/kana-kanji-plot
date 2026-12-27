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
    const checkPicker = async selector => {
      const trigger = el(selector);
      const color = () => trigger.evaluate(button => getComputedStyle(button).backgroundColor);
      const base = await color();
      const rect = await trigger.boundingBox();
      for (const x of [rect.x + 28, rect.x + rect.width - 16]) {
        for (const expanded of [true, false]) {
          await page.touchscreen.tap(x, rect.y + rect.height / 2);
          await trigger.evaluate(async button => {
            const menu = document.getElementById(button.getAttribute('aria-controls'));
            await Promise.allSettled(menu.getAnimations().map(a => a.finished));
          });
          assert.equal(await trigger.getAttribute('aria-expanded'), String(expanded), selector + ' toggle');
          assert.equal(await el('#' + await trigger.getAttribute('aria-controls')).isVisible(), expanded);
        }
      }
      assert.equal(await color(), base, selector + ' still hovered');
      assert.equal(await trigger.evaluate(b => getComputedStyle(b).webkitTapHighlightColor),
                   'rgba(0, 0, 0, 0)');
    };
    const panelGeometry = () => page.evaluate(() =>
      ['#panel', '.sheet-bar', '.sheet-bar [data-close]'].map(selector => {
        const {x, y, width, height} = document.querySelector(selector).getBoundingClientRect();
        return [x, y, width, height];
      }));
    const checkButtons = async selector => {
      const gaps = await el(selector).evaluate(bar => {
        const area = bar.getBoundingClientRect();
        const buttons = [...bar.querySelectorAll('button')].map(b => b.getBoundingClientRect());
        return [buttons[0].left - area.left, area.right - buttons.at(-1).right,
          ...buttons.flatMap((b, i) => [b.top - area.top, area.bottom - b.bottom,
            i ? b.left - buttons[i - 1].right : 0, Math.max(0, 44 - b.height)])];
      });
      assert(gaps.every(gap => Math.abs(gap) < 1), selector + ' has gaps: ' + gaps);
    };
    const close = async () => {
      await el('#panel [data-close]').click();
      await el('#panel').waitFor({state: 'hidden'});
    };
    assert(await input.isVisible(), 'Input should be directly accessible on mobile');
    assert(!await el('figcaption').isVisible());
    await input.fill('筆順');
    await page.setViewportSize({width: 390, height: 844});
    const background = el('.detail > .search');
    const original = await background.boundingBox();
    await page.keyboard.press('Enter');
    await el('[data-open=library]').tap();
    const libraryTab = el('[data-sheet=library]');
    assert.equal(await libraryTab.evaluate(t => getComputedStyle(t).outlineStyle), 'none',
                 'Touch must not leave a keyboard outline');
    await page.keyboard.press('Tab');
    assert(await page.evaluate(() => {
      // WebKit may skip buttons and focus the text field, whose wrapper draws the ring.
      const active = document.activeElement;
      return active.matches(':focus-visible') &&
        getComputedStyle(active.closest('.search') || active).outlineStyle !== 'none';
    }), 'Keyboard focus should remain visible');
    await close();
    await el('[data-open=inspector]').tap();
    await checkPicker('#plot-font');
    await el('[data-sheet=library]').tap();
    assert.deepEqual(await background.boundingBox(), original);
    assert.equal(await background.locator('input').inputValue(), '筆順');
    await checkPicker('#catalog-group');
    await input.fill('木');
    assert.equal(await background.locator('input').inputValue(), '木');
    await el('#clear-character').tap();
    assert.equal(await background.locator('input').inputValue(), '');
    await input.fill('筆順');
    await el('[data-sheet=save]').tap();
    assert.deepEqual(await background.boundingBox(), original);
    await close();
    assert.equal(await el('#character').count(), 1);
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
      const initial = await panelGeometry();
      for (const tab of ['library', 'inspector', 'save']) {
        await el('[data-sheet=' + tab + ']').click();
        assert.deepEqual(await panelGeometry(), initial, 'Panel moved at ' + width + ' on ' + tab);
      }
      await checkButtons('.sheet-bar');
      await close();
      await checkButtons('.mobile-actions');
    }
    await el('[data-open=inspector]').click();
    const beforeError = await panelGeometry();
    await el('#plot-font').click();
    assert.deepEqual(await el('#font-options button').allTextContents(),
                     ['Noto Sans JP Regular', 'ヒラギノ角ゴ ProN W3']);
    await el('#font-options [data-font=hira]').click();
    await el('#choose-file').waitFor();
    assert.deepEqual(await panelGeometry(), beforeError);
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
    // Changing sheets or dismissing one must not change the PNG's stroke filter.
    const enter = async value => {
      await input.fill(value);
      await page.keyboard.press('Enter');
    };
    const group = async key => {
      await el('#catalog-group').tap();
      await el('[data-group="' + key + '"]').tap();
    };
    const check = (ok, reason) => { if (!ok) errors.push(reason); };
    await enter('木');
    const selectSecond = async () => {
      await el('[data-open=inspector]').tap();
      const second = el('#rows button[value="2"]');
      if (await second.getAttribute('aria-pressed') !== 'true') await second.tap();
      assert.equal(await dots.count(), 2);
    };
    await selectSecond();
    await el('[data-sheet=save]').tap();
    await page.getByText('保存時の背景', {exact: true}).tap();
    check((await el('#png-state').textContent()).includes('第2画') && await dots.count() === 2,
          'Save caption cleared the stroke');
    await close();
    await selectSecond();
    await page.touchscreen.tap(20, 20);
    await el('#panel').waitFor({state: 'hidden'});
    check(await dots.count() === 2, 'Backdrop cleared the stroke');
    await el('#preview').tap({position: {x: 4, y: 4}});
    assert.equal(await dots.count(), 8);

    await el('[data-open=library]').tap();
    await el('#append-mode').tap();
    for (const [key, ch, prefix] of [['hiragana', 'あ', ''], ['common', '鬱', 'うつ']]) {
      await group(key);
      if (prefix) await el('#reading').fill(prefix);
      const button = el('#catalog').getByRole('button', {name: ch, exact: true});
      await button.tap();
      assert.equal(await input.inputValue(), '木' + ch);
      await button.tap();
      assert.equal(await input.inputValue(), '木');
      check(await el('#catalog > #' + key).count() === 1 && await el('#reading').inputValue() === prefix,
            'Undo lost the catalog or reading in ' + key);
    }
    await el('#append-mode').tap();
    await group('jis2');
    await close();
    check(await el('#prev').isEnabled() && await el('#next').isEnabled(), '木 lost grade navigation');
    await el('#next').tap();
    check(await input.inputValue() === '本', '木 should advance within grade 1');
    await el('[data-open=library]').tap();
    await group('common');
    await el('#reading').fill('うつ');
    await close();
    check(await el('#prev').isEnabled() && await el('#next').isEnabled(), 'Reading hid 本 navigation');
    await enter('鬱');
    assert(await el('#prev').isDisabled() && await el('#next').isDisabled(), 'Only 鬱 matches うつ');
    await el('[data-open=library]').tap();
    await group('every');
    await close();
    await enter('ぁ');
    assert(await el('#prev').isDisabled() && await el('#next').isEnabled());
    await enter('鬱');
    for (const [width, height] of [[844, 390], [568, 320], [390, 844]]) {
      await page.setViewportSize({width, height});
      await el('[data-open=library]').tap();
      const selected = el('#catalog button[aria-pressed=true]');
      assert.equal(await selected.textContent(), '鬱');
      check(await selected.evaluate(async button => {
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const rect = button.getBoundingClientRect();
        return ['#panel-body', '#catalog'].every(selector => {
          const bounds = document.querySelector(selector).getBoundingClientRect();
          return rect.top >= bounds.top - 1 && rect.bottom <= bounds.bottom + 1;
        });
      }), '鬱 outside the visible list at ' + width);
      await close();
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
test().catch(error => { console.error(error); process.exitCode = 1; });
