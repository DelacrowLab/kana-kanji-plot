# 筆順プロット

KanjiVGの各画をフォントの輪郭と照合し、かな・漢字の始点と終点を240 × 240の字面上に配置するPythonプログラムです。

## 手元のフォントで生成する

リポジトリのルートで仮想環境を作り、依存パッケージをインストールします。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/requirements.txt
python src/plot_font.py --font assets/NotoSansJP-VF.ttf --weight 400 --output sample.svg
```

`--font` に日本語のアウトラインフォント（TTF・OTF・TTC・OTC）を指定します。コレクション内の書体は `--face 0` のように0始まりの番号で選べます。可変フォントは `--weight` を省くと書体の既定値を使います。

`--output sample.svg` で字形と点を表示できます。各画はSVG内の独立したグループです。`--output sample.json` では字形と座標、点の半径、フォント名・ハッシュ・書体番号・ウェイト、筆順原本の版を取得できます。各画の座標順は `[始点x, 始点y, 終点x, 終点y]` です。`radii` の省略時は最上位の `radius` を使います。

斜画や曲線の端では、画の内側の5か所で線幅を測り、中心軸までのずれを推定します。8倍に描画した字形でも両縁までの距離を測り、240単位の字面でずれが0.15単位を超えて減り、残りが0.30単位以内に収まる候補だけを反映します。Noto Sans JP Regularで個別に確認した中心軸の28点は `sources/axis-reviewed.json` に、右払いの終点1,222点（かな・常用漢字397点、その他の収録漢字825点）は `sources/right-falling-ends.json` に収録しています。初回生成時に字形の輪郭、画と端点、補正前の座標、半径を照合して適用します。

未校正の字形では、横画が別の段に重なったときに筆順原本と輪郭の横幅・上下関係を照合します。右払いの終点は輪郭と8倍・16倍の描画で両縁を確認し、中心までのずれが0.50単位を超え、補正後に0.30単位以内となるときに移動します。画の取り違えや短縮の疑いが残ると、CLIは標準エラーに文字・画番号・検査名を表示します。JSONでは各字の `reviewWarnings` に同じ内容を保存します。

このコマンドは指定フォントの輪郭で端点を推定し、1画につき2点あることと円が輪郭に収まることを検査します。出力の正確さは書体によって異なります。

`--text` を省略すると、確認用の「人心永口が」を並べます。「人」は右払いの始点、「心」ははねと点画、「永」は縦画から右払いが分かれる位置と右上の払いとの接点、「口」は下の横画と左右の縦画の終点、「が」は濁点の2画を見比べられます。別の文字列は `--text 'きゃく'` のように指定してください。半角カナは全角カナとして扱います。かなと結合用の濁点・半濁点を別々に入力しても、「が」「ぱ」などは合成済みの文字と同じ座標になります。筆順原本や字形がない文字はエラーにします。フォントや出力した字形の配布条件は各フォントの利用条件に従ってください。

## 校正済みのNoto Sans JP版

```sh
python3 src/build.py --output 'かなの筆順プロット.html'
```

生成したHTMLをブラウザーで開くと、校正済みの6,540字をオフラインで表示・保存できます。Pythonのテストは `python -m unittest discover -s src` で実行できます。フォントはSIL Open Font License 1.1で配布されています。[同梱のライセンス](assets/OFL-Noto-Sans-JP.txt)

## 現在の収録範囲

配布版の漢字は常用漢字とJIS第1・第2水準までを対象とします。第3水準以降の未収録字は生成プログラムの試験にのみ使います。

ひらがな88字、カタカナ93字、常用漢字2,136字、JIS第1水準2,965字、第2水準3,390字を収録しています。重複を除くと全体で6,540字・158,110点です。初期表示は「全て」です。両水準の一覧には常用漢字との重複分も含み、区点順に選べます。「常用漢字」と「常用漢字（教育漢字以外）」は代表音訓でも絞り込めます。「叱・剥・填・頬」と「𠮟・剝・塡・頰」はそれぞれ入力した字体で表示・保存します。

収録文字を1〜5文字入力できます。文字一覧の「一覧から末尾に追加」をオンにすると、選んだ順に並びます。同じ字を続けてもう一度押すと、直前に追加した1字を取り消せます。文字一覧にはTabキーで入り、矢印キーで字を移動し、Enterキーで選択できます。もう一度Tabキーを押すと一覧を抜けます。複数文字はNoto Sans JP Regularの送り幅とベースラインで横に組みます。

「表示設定」の「文字」で字形だけを表示・非表示にできます。文字の濃さの初期値は25%で、非表示中もスライダーで調整できます。点の大きさと色を変更できます。PNGは表示中の画と点を、SVGは全画の始点・終点を別レイヤーで保存します。どちらも背景の初期値は白で、透明に切り替えると中央のプレビューに白とグレーの市松模様を表示します。保存ファイルではその部分が透過します。出力の高さは1,200ピクセルで、横幅は1文字で1,200、2文字で2,030、3文字で2,860、4文字で3,690、5文字で4,520ピクセルです。

保存欄で「PNGを文字あり・なしの2枚で保存（ZIP）」を選ぶと、同じ背景・画・点の設定で2枚をまとめて保存できます。「文字あり」にはスライダーの濃さを使います。

## 配布フォルダの構成

GitHub版には生成用の `src/`、`assets/`、`sources/` の原本データとスクリプトを収録します。完成HTML・一覧画像・制作原稿・文部科学省の参考PDF・配布一式のハッシュ一覧はローカル配布版に含まれます。

| 場所 | 内容 |
|---|---|
| `かなの筆順プロット.html` | 現行の完成版です。 |
| `src/` | HTMLテンプレート、生成処理、計算済み座標、各画の判定記録とテストを収録しました。照合方法の詳細は `src/README.md` にあります。 |
| `assets/` | 生成時とハッシュが一致するNoto Sans JP可変フォントと、そのライセンスを保存しました。 |
| `sources/` | 固定版のKanjiVG原本ZIP、学年別の文字列、文部科学省の配当表を含むPDF、教育漢字の筆画を抽出するスクリプトを収録しました。 |
| `sheets/` | ひらがな・カタカナと各学年の漢字を一覧PNGで確認できます。 |
| `reference/` | 制作過程のAffinity原稿と、端点や接合部を調整した際の比較図を保存しました。 |
| `SHA256SUMS.txt` | ZIPに収録した各ファイルのSHA-256を記録しました。 |

## Macでの再生成

以下は展開したプロジェクトの直下で実行します。既存の座標を使ってHTMLを作り直すにはPython 3だけで足ります。

```sh
python3 src/build.py --output 'かなの筆順プロット.html'
```

座標を再計算する場合や単体テストを実行する場合は、Pythonの仮想環境を作ります。移行元の検証環境はPython 3.14.7、fontTools 4.66.1、NumPy 2.5.3、Pillow 12.3.0でした。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/requirements.txt
python -m unittest discover -s src
```

教育漢字を再計算するには次の順で実行します。標準では確認済みの小1の結果を読み込み、小2〜小6を計算します。小1にも新しい推定方法を適用する場合は `--recompute-grade1` を追加します。かなを再計算する場合は、漢字の生成前に `python src/precompute.py --font assets/NotoSansJP-VF.ttf` を実行してください。

```sh
python src/kanji.py --font assets/NotoSansJP-VF.ttf --jobs 4
python src/build.py --output 'かなの筆順プロット.html'
python -m unittest discover -s src
```

漢字の生成時には点数に加えて端点の位置も検査します。画番号と実測位置は生成先の `*-position-audit.json` で確認できます。対象部品と校正後の検査手順は `src/筆画の再発対策.md` に記載しています。

例として、小6の一覧PNGは次のコマンドで生成できます。

```sh
python src/kanji_sheet.py --font assets/NotoSansJP-VF.ttf --grade 6 --output 'sheets/小学6年生の漢字の始点と終点.png'
```

Google ChromeとNode.js 22以降があるMacでは、次のコマンドで完成版の入力、学年切り替え、各点の円周、PNG・SVGの保存、デスクトップ幅とモバイル幅での表示を検証できます。最後の引数に検証用の一時フォルダを渡します。

```sh
node src/smoke.mjs '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' 'かなの筆順プロット.html' "$(mktemp -d)"
```

原本との照合が必要な場合は `python3 sources/read_source.py` で `src/education-source.json` を再抽出できます。移行直後のファイルを端末で確認するには、変更を加える前にプロジェクトの直下で `shasum -a 256 -c SHA256SUMS.txt` を実行してください。

JIS第1水準の追加863字は `python src/jis.py --jobs 4` で、第2水準の追加3,360字は `python src/jis.py --level 2 --jobs 4` で再計算します。続いて字組み用の座標とHTMLを生成します。

教育漢字以外の常用漢字を再計算する場合は `python src/joyo.py --jobs 4`、`python src/type_metrics.py --font assets/NotoSansJP-VF.ttf`、上記のHTML生成の順に実行します。

## 資料の出典

常用漢字の本表と代表音訓は[文化庁の索引](https://www.bunka.go.jp/seisaku/kokugo_nihongo/kokugo_shisaku/joyokanjihyo_sakuin/)に従い、コードポイントはUnicode 17.0のkJoyoKanjiと照合しました。

漢字の学年と配列は文部科学省「小学校学習指導要領」の「学年別漢字配当表」に従っています。[文部科学省のPDF](https://www.mext.go.jp/content/20230120-mxt_kyoiku02-100002604_01.pdf#page=44)

筆順はUlrich Apelと貢献者によるKanjiVGから取得しました。固定コミットは `9b39713b8901dbd8ac7fc69d27935168e3e44553` です。抽出した筆順と派生した端点座標のライセンスはCC BY-SA 3.0です。[KanjiVG原本](https://github.com/KanjiVG/kanjivg/tree/9b39713b8901dbd8ac7fc69d27935168e3e44553) ／ [ライセンス](https://creativecommons.org/licenses/by-sa/3.0/)
