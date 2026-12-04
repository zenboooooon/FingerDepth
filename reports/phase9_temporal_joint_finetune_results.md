# Phase 9 Student非凍結の共同微調整結果

- 実施日: 2026-10-13（Asia/Tokyo）。設定は `configs/temporal_joint_finetune.toml`。
- trainは6動画、validationは1動画。独立testはない。Depth Proの指先深度を疑似ラベルとする。
- 初期Studentは今回の7動画で学習またはcheckpoint選択されている。さらに共同学習のcheckpointを同じvalidation動画で選んだ。**以下は探索的な比較であり、未知撮影での改善を示さない。**

## 学習

固定Student＋T=8 Temporalのcheckpointから開始し、画像ViTを含むStudent全体とTemporalを同時に更新した。各時点のStudent深度を画像から勾配付きで再計算し、Temporalの入力と残差の基準に用いた。8フレームの履歴には教師ラベルが無効な観測も残した。trainのみ水平反転を追加し、各epochで51,912件の有効教師を使用した。学習後に元PNG 29,199件をprepared manifestのSHA-256と照合し、不一致は0件だった。

AdamWの学習率はViTが3e-6、Studentの残りが3e-5、Temporalが1e-4。TemporalのHuber lossにStudent単体のHuber lossを重み0.25で加えた。5 epoch学習し、validation MAEが最小のepoch 3を保存した。ViTの初期重みSHA-256 `1f7f590e9d8919f6acac213ff1a251b02c501e9dc41011cf6be1963e5fd06097` は、最良checkpointで `fa6a5d60e58b45c900e3fe06766f92cd655fc6dbc13f9342e92485fc27532f4f` に変わり、各epochの最初のViT勾配も非ゼロだった。

| epoch | validation Student MAE | validation 共同Temporal MAE |
| ---: | ---: | ---: |
| 0（初期） | 15.190 mm | 17.443 mm |
| 1 | 19.457 mm | 19.658 mm |
| 2 | 20.634 mm | 21.177 mm |
| **3（採用）** | **14.535 mm** | **14.536 mm** |
| 4 | 26.234 mm | 26.465 mm |
| 5 | 18.165 mm | 18.224 mm |

train lossは下がった一方、validation MAEはepoch間で大きく変動した。epoch 3のvalidation MAEと下表の逐次評価値の微差は、バッチ推論と逐次推論の数値差による。

## validationの逐次比較

全方式を**同じ1,042フレーム**で比較した。EMAは元の比較で選ばれた係数α=0.4を両Studentに固定して使用した。深度差分MAEは連続する979組で計算した。単位はすべてmm。

| 方式 | MAE | RMSE | p95絶対誤差 | 深度差分MAE |
| --- | ---: | ---: | ---: | ---: |
| 元Student | 15.179 | 32.493 | 41.016 | 13.280 |
| 元Student＋EMA | 14.333 | 31.882 | 34.122 | 11.015 |
| 再学習Student | 14.538 | 31.872 | 31.738 | 11.879 |
| **再学習Student＋EMA** | **14.161** | **31.786** | **30.107** | **10.709** |
| Student＋共同Temporal | 14.540 | 31.842 | 31.776 | 11.879 |

再学習Studentは元StudentよりMAEが0.640 mm低い。一方、共同Temporalは再学習Student単体とほぼ同じで、追加の改善は確認できなかった。最良の再学習Student＋EMAは元Student＋EMAより0.172 mm低い。ただし、0.2–0.4 m帯では元EMAのMAE 9.898 mmに対して再学習EMAは10.090 mmであり、全距離帯で改善したわけではない。短い履歴の36フレームでも再学習EMAは15.643 mmで、元EMAの14.283 mmより悪かった。

validation全1,256フレームのうち観測有効は1,224、教師フィルター通過は1,042。教師は有限だがフィルターから外れた182フレームを含めると、元Student＋EMAのMAEは199.561 mm、再学習Student＋EMAは199.079 mmとなる。大きな教師外れ値が残る集合なので、主比較にはフィルター後を使う。共同Temporalのfallbackは0件、新たに観測不能になったフレームも0件。

RTX 5090で共同Temporal部分のみの逐次推論はp50 0.457 ms、p95 0.474 ms。画像読込・PNG SHA-256検証・前処理・再学習Student推論はbatch=32の総処理時間から31.36 ms/frameであり、batch=1のレイテンシではない。手検出は含まない。

## 判断と成果物

今回の共同Temporalは採用しない。再学習Student＋EMAの改善幅は小さく、validationをcheckpoint選択にも使用しているため、独立した性能改善とは扱わない。採用判断には別撮影の独立testと、Studentのtrain推定にsession単位のOOF checkpointが必要である。

- 最良checkpoint: `outputs/phase9_temporal/joint_runs/b8c45f4e83ba26e3/best_checkpoint.pt`（復元には初期Student checkpointも必要）
- 学習設定と重みの検証情報: `outputs/phase9_temporal/joint_runs/b8c45f4e83ba26e3/run_manifest.json`
- epoch履歴: `outputs/phase9_temporal/joint_runs/b8c45f4e83ba26e3/history.json`
- 逐次評価とフレーム別CSV: `outputs/phase9_temporal/joint_runs/b8c45f4e83ba26e3/joint_evaluation_validation/`
