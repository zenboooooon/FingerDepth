# Phase 9 ランダム初期値からの学習結果

- 実施日: 2026-10-13（Asia/Tokyo）。Depth Proの指先深度を疑似ラベルとする。
- trainは6動画、validationは1動画。trainはidentityと水平反転を使用し、各epochで有効教師51,912件を学習した。validationの有効教師は1,042フレーム。独立testはない。
- StudentのViTを`pretrained=False`で新規生成し、Temporalも新規生成した。Studentの最終回帰層は重み0・biasをtrain教師平均0.313185 mに、Temporalの最終残差層は0に初期化する設計である。既存checkpointの重みを学習初期値には使用していない。

## 学習条件

両runともT=8、AdamW、StudentのViT・残りの層・Temporalの学習率はそれぞれ1e-4、最大12 epoch、early stopping patience 4、seed 20261015。TemporalにはHuber loss（delta 0.01 m）を用い、Student補助損失だけを変更した。checkpointは共同Temporalのvalidation MAEで選択した。

| run | Student補助損失 | 完了epoch | 最良epoch | 最良epochのStudent MAE | 最良epochの共同MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `dc08d5ede77e760e` | Huber × 0.25 | 10 | 6 | 78.476 mm | 21.441 mm |
| `c86321c50bdc6e62` | MSE × 1.0 | 6 | 2 | 74.101 mm | 22.698 mm |

初期状態のvalidation MAEは両runとも73.033 mm。train lossは各runで下降したが、Student単体のvalidation誤差は十分には下がらなかった。最良checkpointではViTの重みSHA-256が両runとも初期値と異なり、画像encoderは凍結されていない。

## validationの逐次比較

教師フィルターを通った**同じ1,042フレーム**の結果。元Studentと元Student＋EMA（α=0.4）は両runで共通の参照値。scratch Student＋EMAはほぼ定数予測のため、対応するscratch Studentと同じ値だった。単位はすべてmm。

| 方式 | MAE | RMSE | p95絶対誤差 | bias |
| --- | ---: | ---: | ---: | ---: |
| 元Student | 15.179 | 32.493 | 41.016 | -4.597 |
| 元Student＋EMA | **14.333** | **31.882** | **34.122** | -4.838 |
| scratch Student、Huber補助 | 78.476 | 92.914 | 144.043 | -64.107 |
| scratch Student＋Temporal、Huber補助 | 21.441 | 37.287 | 54.627 | -11.028 |
| scratch Student、MSE補助 | 74.101 | 87.706 | 136.230 | -56.294 |
| scratch Student＋Temporal、MSE補助 | 22.698 | 38.948 | 51.510 | -17.369 |

両scratch runのTemporalはStudent単体より誤差を大きく減らしたが、元Studentや元Student＋EMAには届かなかった。validation全1,256フレームのうち元Student・scratch Studentとも観測有効は1,224。新たな観測無効化とTemporal fallbackは両runとも0件だった。

## Studentの定数化

各best checkpointをCPUのfloat32で復元し、trainとvalidationから等間隔に選んだ有効identity画像を各64枚ずつ推論した。入力画像とランドマークが異なっても、Studentの予測はほぼ一定だった。

| run | train予測平均 | train予測標準偏差 | validation予測平均 | validation予測標準偏差 |
| --- | ---: | ---: | ---: | ---: |
| Huber補助 | 0.302523 m | 0.0000031 m | 0.302519 m | 0.0000020 m |
| MSE補助 | 0.310614 m | 0.0000014 m | 0.310613 m | 0.0000012 m |

train教師の平均・中央値は0.313185 m・0.302490 m、validation教師は0.366841 m・0.377197 m。定数に近いStudent予測と動画間の深度分布差が、validationでの大きな誤差に対応する。Huber runの定数予測はtrain中央値に近い。MSEへ変更しても、最良epoch 2では入力に応じたStudent推定を獲得できなかった。両runでViT自体は更新されたため、原因を単純な重み凍結とは説明できない。Temporalがどの入力特徴をどれだけ利用したかは、この評価だけでは確定しない。

## 評価範囲と成果物

観測キャッシュは元Studentの推論に基づいて作られ、観測有効判定と比較用の元Student予測を含む。scratchモデルの初期重みには使っていないが、学習・評価の対象フレームはこのキャッシュに制約される。両checkpointを同じvalidation動画で選択し、元Studentの学習・選択にもこの動画が関係する。**結果は探索的であり、未知撮影への汎化を示さない。**

- Huber run: `outputs/phase9_temporal/joint_runs/dc08d5ede77e760e/run_manifest.json`、`history.json`、`joint_evaluation_validation/evaluation.json`。
- MSE run: `outputs/phase9_temporal/joint_runs/c86321c50bdc6e62/run_manifest.json`、`history.json`、`joint_evaluation_validation/evaluation.json`。
- 設定: `configs/temporal_joint_random.toml`、`configs/temporal_joint_random_mse.toml`。

## Student単体学習

共同学習でStudent予測がほぼ定数になったため、同じStudent datasetからViTと融合部を初期化して単体でも学習した。`--no-pretrained`、encoder・head学習率とも1e-4、batch 32、float32、warmup 0.05、最大40 epoch、early stopping patience 12、seed 20261015。画像ViTは凍結せず、6 train動画の51,916標本と1 validation動画の1,043標本を使用した。14 epochで終了し、最良checkpointはepoch 2だった。

| 方式 | validation標本 | MAE | RMSE | p95絶対誤差 | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: |
| 元Student（事前学習ViT） | 1,043 | **15.177 mm** | **32.480 mm** | **40.991 mm** | **0.878** |
| scratch Student単体 | 1,043 | 24.899 mm | 40.162 mm | 63.448 mm | 0.804 |
| train教師平均を常に予測 | 1,043 | 72.647 mm | 86.027 mm | 133.631 mm | — |

元Studentとscratch Studentは同じdataset manifestを使い、検証CSVの1,043 sample IDと教師値は完全一致した。共同評価で使った1,042フレームに絞ると、元Student 15.179 mm、scratch単体Student 24.897 mmだった。scratch単体の検証予測の標準偏差は50.900 mmで、教師との相関も0.804ある。画像ViTの初期・最良checkpointの重みSHA-256も異なり、共同scratchとは違って入力依存の深度を学習できた。

単体scratchは元Studentより誤差が大きい。元Studentとの比較では、事前学習の有無に加えてencoder学習率（元1e-5、scratch 1e-4）と精度（元bfloat16、scratch float32）が異なる。また単体scratchと共同scratchでもbatch、precision、scheduleが異なる。**定数化の原因を単一の設定差には帰せない。**同じvalidation動画をcheckpoint選択に使っており、独立testはない。

- scratch単体: `outputs/phase9_temporal/student_random_init_6train/run_manifest.json`、`best_checkpoint.pt`、`validation_predictions_filtered.csv`。
- 元Student: `outputs/retrain_img6681_6682/fusion_layers_2/run_manifest.json`、`validation_predictions_filtered.csv`。
