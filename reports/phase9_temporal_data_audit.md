# Phase 9 データ監査

- 監査日: 2026-10-13（Asia/Tokyo）。設定: `configs/temporal_training.toml`。
- train 6動画、validation 1動画、独立test 0動画。分割はsession単位で固定した。
- 固定Student: `outputs/retrain_img6681_6682/fusion_layers_2/best_checkpoint.pt`。このcheckpointの学習・選択に7動画すべてが含まれる。train推定はOOFではなく、validationもStudentのcheckpoint選択に使用された。今回の比較は探索的な動作確認であり、未知撮影への汎化評価ではない。
- 各動画のhand detector設定は`num_hands=1`。複数手が映った場合の曖昧さは元記録から十分には監査できない。

| sequence | split | FPS | 全frame | 教師候補 | 8窓 full / short | 16窓 full / short |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| f-move-4-8e71cad047e1 | train | 59.94 | 5,659 | 5,528 | 5,349 / 179 | 5,235 / 293 |
| f-move-5-b10c50fb31d7 | validation | 59.94 | 1,256 | 1,224 | 1,186 / 38 | 1,154 / 70 |
| finger-movement-3-6050106a4dc2 | train | 59.94 | 3,206 | 2,533 | 2,343 / 190 | 2,183 / 350 |
| finger-movement-4-1a9bbadaa0af | train | 59.93 | 661 | 604 | 590 / 14 | 574 / 30 |
| finger-movement-f052d06f5b8e | train | 29.99 | 267 | 217 | 198 / 19 | 182 / 35 |
| img-6681-ec4ff382e615 | train | 59.94 | 12,136 | 11,777 | 11,524 / 253 | 11,346 / 431 |
| img-6682-ecff609795d6 | train | 59.93 | 7,799 | 7,316 | 7,125 / 191 | 6,970 / 346 |

窓数はpreparedのlandmarkと教師manifestから数えた**Student推論前の候補数**。教師スパイクと0.8 m以上の深度はloss用マスクだけに適用し、入力履歴は切らない。preparedでの全frameは30,984件。実際の観測キャッシュではStudent深度も判定に加わる。

## 観測キャッシュ

| split / variant | 全行 | 有効観測 | loss用教師有効 | 教師深度上限 | 教師スパイク |
| --- | ---: | ---: | ---: | ---: | ---: |
| train / identity | 29,728 | 27,975 | 25,956 | 1,828 | 191 |
| train / hflip | 29,728 | 27,975 | 25,956 | 1,828 | 191 |
| validation / identity | 1,256 | 1,224 | 1,042 | 169 | 13 |
| **合計** | **60,712** | **57,174** | **52,954** | **3,825** | **395** |

identityで教師がマスクされても履歴に残る有効観測は2,201件。identityのリセット理由は`start` 82件、左右切替121件、手欠落1,517件、landmark無効268件、急移動2件。キャッシュ生成後に再実行し、入力・実装fingerprintと観測JSONLのSHA-256が一致して再利用できることを確認した。

- キャッシュ: `outputs/phase9_temporal/cache_six_train_exploratory_v2/dataset_manifest.json`
- 全観測: `outputs/phase9_temporal/cache_six_train_exploratory_v2/observations.jsonl`
