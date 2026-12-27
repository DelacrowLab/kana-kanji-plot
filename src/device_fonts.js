    // Pages only. The two installed faces are rasterized here, never fetched or uploaded.
    const device = (() => {
      const names = {
        yu: ['YuGothic-Regular', 'Yu Gothic Regular', '游ゴシック Regular'],
        hira: ['HiraKakuProN-W3', 'Hiragino Kaku Gothic ProN W3', 'ヒラギノ角ゴ ProN W3']
      };
      const faces = new Map(), tables = new Map();
      const help = document.getElementById('device-help');
      const choice = document.getElementById('device-choice');
      const message = document.getElementById('device-message');
      const file = document.getElementById('device-file');
      const current = document.getElementById('font-current');
      const canvas = document.createElement('canvas');
      const scale = 5, size = 240 * scale;
      let context, serial = 0, request = 0, loading = false, reason = '';

      function render(key, family, ch, sample = false) {
        if (!context) {
          canvas.width = canvas.height = size;
          context = canvas.getContext('2d', {willReadFrequently: true});
          context.scale(scale, scale);
          context.fillStyle = INK;
        }
        if (!tables.has(key)) {
          tables.set(key, JSON.parse(document.getElementById('device-' + key).textContent));
        }
        const [dx, dy, radius, area, strokes] = tables.get(key)[ch];
        // 166-unit em centered in the 240-unit cell, using each face's ascent.
        const baseline = 37 + 166 * (key === 'yu' ? 1802 / 2048 : 0.88);
        context.clearRect(0, 0, 240, 240);
        context.font = '166px ' + family;
        context.fillText(ch, 37 - dx, baseline - dy);
        const pixels = context.getImageData(0, 0, size, size).data;
        let total = 0;
        for (let i = 3; i < pixels.length; i += 4) total += pixels[i];
        // Guard both weight substitutions and individual glyph fallback.
        if (Math.abs(total / (255 * scale * scale * area) - 1) > 0.06) return null;
        for (const stroke of strokes) {
          for (const i of [0, 2]) {
            const x = Math.floor(stroke[i] * scale), y = Math.floor(stroke[i + 1] * scale);
            if (pixels[4 * (y * size + x) + 3] < 128) return null;
          }
        }
        if (sample) return true;
        return {metrics: [166, dx, dy], glyph: {image: canvas.toDataURL(), strokes,
          radii: strokes.map(() => [radius, radius])}};
      }

      function show(text = '', prompt = false) {
        help.hidden = !text;
        message.textContent = text;
        choice.hidden = !prompt;
      }

      function prepare(key, chars) {
        if (key === 'noto') return true;
        const face = faces.get(key);
        if (!face || loading) return false;
        const cache = plots[key];
        for (const ch of new Set(chars)) {
          let item = cache.get(ch);
          if (!item) {
            try { item = render(key, face.family, ch); } catch { item = null; }
            if (!item) {
              show('「' + ch + '」の字形が合いません。' + fontNames[key] + ' を選び直してください。', true);
              return false;
            }
          }
          cache.delete(ch);
          cache.set(ch, item);
          if (cache.size > 16) cache.delete(cache.keys().next().value);
        }
        show();
        return true;
      }

      async function select(key, source) {
        const id = ++request;
        current.style.fontFamily = '';
        loading = false;
        show();
        if (key === 'noto') return;
        if (faces.has(key) && !source) {
          current.style.fontFamily = faces.get(key).family;
          return;
        }
        loading = true;
        show('端末の書体を確認中…');
        if (source) {
          const previous = faces.get(key);
          if (previous) document.fonts.delete(previous);
          faces.delete(key);
          plots[key].clear();
          updateCharacter();
        }
        for (const name of source ? [null] : names[key]) {
          let face;
          try {
            const data = source ? await source.arrayBuffer() : 'local("' + name + '")';
            if (request !== id) return;
            face = new FontFace('PlotDevice' + (++serial), data);
            await face.load();
            if (request !== id) return;
            document.fonts.add(face);
            if ([...'木筆順が'].every(ch => render(key, face.family, ch, true))) {
              faces.set(key, face);
              break;
            }
          } catch { /* Unavailable or unsupported local font. Try another name. */ }
          if (face) document.fonts.delete(face);
          if (request !== id) return;
        }
        if (request !== id) return;
        loading = false;
        const face = faces.get(key);
        if (face) {
          document.querySelector('#font-options [data-font="' + key + '"]').style.fontFamily =
            current.style.fontFamily = face.family;
          show();
        } else {
          reason = source ? '書体または太さが合わないか、ファイルを読み込めません。' : '端末の書体を確認できませんでした。';
          show(reason + fontNames[key] + ' のファイルを選んでください。', true);
        }
        updateCharacter();
      }

      document.getElementById('choose-file').addEventListener('click', () => file.click());
      file.addEventListener('change', () => {
        const source = file.files[0];
        file.value = '';
        if (source && plotFont !== 'noto') select(plotFont, source);
      });
      return {select, prepare, notice: () => loading ? '書体を確認中…' :
        '表示設定で書体を選び直すか、端末のフォントを選択してください。'};
    })();
