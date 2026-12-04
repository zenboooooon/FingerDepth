# Phase 9 Temporal Transformer 初回比較結果

- 日付: 2026-10-13（Asia/Tokyo）。設定: `configs/temporal_training.toml`。
- train 6動画、validation 1動画、独立testなし。固定Studentは`outputs/retrain_img6681_6682/fusion_layers_2/best_checkpoint.pt`。
- 教師はDepth Pro疑似ラベルであり、実測ground truthではない。Studentの学習・checkpoint選択には今回の7動画が含まれ、train推定もOOFではない。**以下は探索的な比較で、未知撮影への汎化を示さない。**

## 実装・学習

preparedの全30,984フレームからidentityとtrain hflipを生成し、観測キャッシュは60,712行。有効観測は57,174行、loss用教師有効は52,954行（hflipを含む）。identityで教師がマスクされても入力履歴に残る観測は2,201件。入力・実装fingerprintによるキャッシュ再利用検証に成功した。

T=8、d_model=64、2層/4ヘッド、Huber delta=0.01 m、AdamWで学習。9 epochで早期停止し、最良checkpointはepoch 1。訓練Huber lossは最初のepochの4.33e-5から最終epochの4.00e-5に低下したが、validation MAEは改善しなかった。

## validation比較

全方式が同じフレームと教師フィルターを使用。EMA係数は`0.1, 0.2, 0.4, 0.6, 0.8, 1.0`からvalidationの動画macro MAEで選び、0.4となった。Temporalのcheckpoint選択も同じvalidation動画によるため、独立した性能推定ではない。

| 方式 | フィルター後MAE | RMSE | p95絶対誤差 | bias | 連続frameの深度差分MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Student | 0.01518 m | 0.03249 m | 0.04102 m | -0.00460 m | 0.01328 m |
| Student＋causal EMA | 0.01433 m | 0.03188 m | 0.03412 m | -0.00484 m | 0.01101 m |
| T=8 Temporal | 0.01745 m | 0.03490 m | 0.04761 m | -0.01167 m | 0.01296 m |

フィルター後1,042フレーム、有限な教師があるフィルター前1,224フレーム、教師除外182フレーム。フィルター前集合のMAEはStudent 0.20040 m、EMA 0.19956 m、Temporal 0.20353 mで、大きな教師外れ値に全方式が影響される。Temporalのfallbackは0件。逐次再生のリセットは`start` 2件、左右切替6件、手欠落32件。短い履歴（T未満）のフィルター後36フレームではMAEがStudent 0.01434 m、EMA 0.01428 m、Temporal 0.01626 m。

NVIDIA GeForce RTX 5090、CUDA、batch=1でウォームアップと同期を行った。Temporal部分の逐次推論はp50 0.450 ms、p95 0.470 ms。validation冒頭の有効100フレームで画像読込・前処理・Studentまでの遅延はp50 30.61 ms、p95 48.25 ms、Temporalを加えるとp50 31.28 ms、p95 48.93 ms。手検出はこの計測に含まない。単発Student推定とキャッシュ時のbatch推定には最大0.00195 mの数値差があった。静止・反転区間の注釈、追従遅延、利用端末上の速度は未測定。

## 判断

初回T=8はStudentとEMAのどちらも上回らないため採用しない。計画の条件に従い、T=1/4/16と3 seedの拡大実験は、初回構成が有望になった段階で行う。独立testとOOF Studentがないため、現状の数値を本評価の改善とは扱わない。

- キャッシュ: `outputs/phase9_temporal/cache_six_train_exploratory_v2/dataset_manifest.json`
- 学習: `outputs/phase9_temporal/runs/b3e6923db65778ba/run_manifest.json`
- 評価: `outputs/phase9_temporal/runs/b3e6923db65778ba/evaluation_validation/evaluation.json`
- フレーム別CSV・時系列SVG: 同じ`evaluation_validation/`内。
