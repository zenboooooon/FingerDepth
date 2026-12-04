# Phase 9: 指先深度の時系列Transformer 実装計画

- 作成日: 2026-10-13（Asia/Tokyo）
- 対象: `depth_for_task`
- 状態: 実装前の計画。モデル追加・学習・性能評価は未実施。

## 1. 目的と合意事項

既存の単一フレームStudentの後段に、小型のdecoder-only Transformerを追加する。
現在フレームを含む直近の人差し指landmarkとStudent推定深度を入力し、
現在フレームの指先深度を補正する。

- 現在フレームのlandmarkとStudent推定深度を使用する。
- 基準構成は現在1フレーム＋過去7フレーム、合計8フレーム。
- landmarkは人差し指のMCP/PIP/DIP/TIP（MediaPipe 5/6/7/8）の画像平面XY。
- 出力はカメラ光軸方向のZ［m］。既存Studentと座標系・単位をそろえる。
- 既存Studentは固定し、新しい時系列部分を学習する。
- 初版の教師値は既存のDepth Pro疑似ラベル。実測ground truthとは区別する。

初版の到達点は、キャッシュ生成、時系列学習、動画単位の評価、逐次推論までを実装し、
同じ評価フレームで既存Student・平滑化・時系列モデルを比較できる状態とする。

## 2. 既存実装の確認結果

| 既存ファイル | 確認できた内容 | 今回の扱い |
| --- | --- | --- |
| `src/fingertip_depth/student_model.py` | `FingertipDepthStudent`がViT画像特徴とlandmark XYを融合し、深度scalarを出力 | 前段モデルとして固定して利用 |
| `src/fingertip_depth/student_training.py` | 学習標本、画像前処理、教師スパイク除外、回帰指標 | 前処理・指標を再利用。教師除外はloss用マスクへ変換 |
| `src/fingertip_depth/pseudo_label_inputs.py` | prepared manifestとフレーム記録。timestamp、画像、手検出の採否・理由を保存 | 時系列の元データとして利用 |
| `src/fingertip_depth/pseudo_labels.py` | 採用された教師ラベルと元フレームの対応を保存 | 元フレームへ教師値を結合 |
| `src/fingertip_depth/student_dataset.py` | sequence単位分割、trainの水平反転、元フレームの出典 | 分割・拡張規則を引き継ぐ |
| `src/fingertip_depth/student_trajectory_demo.py` | checkpoint復元とStudent推論があるが、既存デモの入力構造に依存 | 必要な共通処理だけ切り出す |
| `configs/training_pipeline.toml` | landmark 5/6/7/8、教師スパイク除外、教師深度0.8 m以上の除外 | 初回比較の教師採否条件として記録 |
| `README.md` | 現行経路は単一フレームStudent。Temporal Transformerは未使用 | 新規経路と実行方法を追記 |

注意点:

- `StudentTrainingSample`にはframe番号はあるがtimestampフィールドがない。
  教師採用済み標本だけを並べると、観測できたのに教師が棄却されたフレームも失われる。
  preparedの全フレーム記録を基準にする。
- `hand_index`は検出結果内の番号であり、永続的な追跡IDとは見なさない。
- 既存Studentの画像前処理はbicubicで直接リサイズし、XYを[0, 1]から[-1, 1]へ変換する。
  checkpointの前処理設定を復元して使う。
- 既存の教師スパイク判定は前後の教師値を参照するオフライン処理。
  その判定結果を入力特徴、Attentionマスク、履歴リセット条件へ流用しない。
- 使用するcheckpoint、利用可能な連続動画数、独立test集合の有無は実装開始時に監査する。
  既存レポートの動画数や精度を、新モデルの学習条件・性能として扱わない。

## 3. モデル仕様

### 3.1 フレームトークン

時刻sの入力は10次元とする。

```text
x_s = [
  u5, v5, u6, v6, u7, v7, u8, v8,   # 8次元
  normalized_student_depth_s,         # 1次元
  delta_time_seconds_s                # 1次元
]
```

- XYは既存Studentと同じ[-1, 1]へ変換する。
- Student深度の平均・標準偏差はtemporal trainのidentity観測だけから求め、
  validation/testには固定値を適用する。標準偏差には下限を設ける。
- 時間差は実timestampから秒単位で算出する。segment先頭は0とする。
  窓を切り出しても、segment内で計算済みの時間差は維持する。
- 教師深度、教師の採否・棄却理由、将来フレーム由来の量は特徴に含めない。
- 補正後の出力を次フレームの入力深度として再投入せず、常にStudent推定を保存する。

### 3.2 ネットワークと入出力契約

```text
各フレームの10次元特徴
  → MLP (10 → 64 → 64) + 学習可能な位置埋め込み
  → causal Transformer block × 2
  → LayerNorm + MLP (64 → 32 → 1)
  → Student深度への残差加算
```

| 項目 | 初期値 |
| --- | --- |
| context_length | 8 |
| d_model | 64 |
| num_layers / num_heads | 2 / 4 |
| FFN次元 | 256 |
| activation | GELU |
| dropout | 0.1 |
| ブロック | Pre-LayerNorm、Self-AttentionとFFNに残差接続 |
| cross-attention | 使用しない |
| 補正ヘッドの最終Linear | weight/biasを0で初期化 |

```python
forward(
    features,          # float32 [B, T, 10]、正規化済み
    base_depth_m,      # float32 [B, T]、残差加算用の元のStudent深度
    valid_lengths,     # int64 [B]、1以上T以下
) -> prediction_m      # float32 [B, T]
```

各位置sについて `prediction_s = base_depth_s + correction_s` とする。
通常の出力・初版の学習対象には、各窓の最後の有効位置だけを使う。
全位置の出力は因果性の検証にも使用する。

初版では明示的なcausal maskを渡すSelf-Attention層を用いる。
PyTorchのEncoder系ブロックを再利用する場合も、モデルの仕様は
「cross-attentionのない、未来位置を参照しないdecoder-only」とする。

### 3.3 Attentionとpadding

- 位置iはj <= iだけにAttentionする。
- 有効フレームを先頭から時刻順に並べ、右側をpaddingする。
- padding位置をkeyとして参照しない。最後の有効位置は `valid_lengths - 1` で取得する。
- padding値は有限な0で埋め、padding位置の出力は損失・評価に使わない。
- 有効長0の窓はモデルに渡さない。右paddingと組み合わせ、全keyがmaskされた行のNaNを防ぐ。
- 位置埋め込みは窓内の0〜T-1。学習・評価・逐次推論で同じ窓生成処理を使う。

## 4. 時系列データの構築

### 4.1 データ契約とキャッシュ

preparedのフレーム記録を順に読み、固定Studentの推定と教師値を結合する。
教師がないフレームにも、入力観測が有効ならStudent推論を実行する。

| 保存項目 | 内容 |
| --- | --- |
| session_id / sequence_id / split | 撮影session、動画、temporal train/validation/test |
| frame_index / timestamp_ms | 元動画のframe番号と時刻 |
| hand_index / handedness / segment_id | 元検出情報と、観測だけで決める連続区間 |
| augmentation_variant | identityまたはhflip |
| landmark_xy | 順序5/6/7/8を固定したXY。保存時は[0, 1] |
| student_depth_m | 対応画像から得た単一フレーム推定。無効時はnull |
| observation_valid / reset_reason | 推論時にも判断できる観測の有効性と境界理由 |
| target_depth_m / target_valid / target_rejection_reason | 教師値と損失・評価用の採否 |
| student_checkpoint_sha256 / fold_id | 推定元モデルとOOFの出典 |
| 元画像・prepared・teacher manifestの参照 | 対応付けと再現性のための情報 |

キャッシュは新しいformat/versionのmanifestとJSONLで保存する。
NaN/InfinityはJSONへ書かず、無効値はnullと理由で表現する。
元データ、checkpoint、画像前処理、特徴・追跡設定、実装hashを記録し、
入力が変わったキャッシュを再利用しない。

教師値は `sequence_id + frame_index + hand_index` で対応を確認して結合する。
segment_idは推論時の履歴用であり、教師との結合キーに置き換えない。

### 4.2 同じ手の連続区間

初版は単一手のシーンを対象とし、複数手を同時追跡する処理は後続に分ける。

- 観測有効条件: 対象4点が存在し画面内、Student深度が有限かつ正、単一手として特定できる。
- 手検出欠落、複数手で対象が曖昧な状態、左右の切替、観測の不連続でsegmentを切る。
- 座標の連続性は人差し指4点の移動量を手掛かりに判定し、
  閾値は設定へ保存する。急な正常動作を過度に除外していないか評価する。
- timestampが重複・逆行した入力はデータ不整合として報告する。
  frame欠落や設定した時間差上限超過では履歴をリセットする。
- 教師スパイク・教師欠落・教師深度上限だけではsegmentを切らない。

手の同一性を完全に保証する追跡器とはせず、再検出・複数手・急動作での挙動と
リセット件数をレポートする。オンライン・オフラインで同じ判定を呼ぶ。

### 4.3 窓とマスク

- 窓は `split / sequence / segment / augmentation / Student fold` をまたがない。
- 元frame番号・timestampを保持する。教師棄却フレームを削除して時間軸を詰めない。
- `observation_valid`は履歴構成に使う。`target_valid`は損失と指標の対象選択に使う。
- 現在の教師が無効でもオンライン評価では推論を継続し、次の履歴にも残す。
- 初版の訓練標本は「現在の観測と教師が有効な窓」。過去の教師値はモデルに渡さない。
- 開始直後の短い窓も使う。必要に応じ、訓練時に履歴長を1〜Tへ短縮して補う。

### 4.4 分割とStudent由来の情報漏洩

分割は窓生成より先にsession単位で固定する。
同一撮影のclip・再encode・反転画像は同じsplitへ入れる。
既存の同一動画末尾7%分割は、未知撮影への性能評価として使わない。

本評価では、Student側も含めた学習・モデル選択の履歴を確認する。

1. temporal validation/testのsessionを、Studentの学習およびcheckpoint選択から外す。
2. temporal trainには、session単位で分割したout-of-fold（OOF）Student推定を優先する。
   各対象foldの推定には、そのfoldを学習・前処理統計・checkpoint選択に使っていないStudentを使う。
3. 同じsequenceの窓では同じfoldのStudent推定を使う。
4. validation/testおよび最終推論には、許可されたtrain集合で学習した固定Studentを使う。
   OOFと最終Studentの誤差分布の差も確認する。
5. データ不足時は、既存checkpointによる動作確認を先行できる。
   in-sample推定の実験はその旨を記録し、本評価の改善とは区別する。
6. 独立test動画がなければvalidation結果までを報告し、test評価は未実施と明記する。

OOF用Student学習は既存の学習経路を利用し、動画割当とcheckpoint対応を保存する。
初版から自動的な多段学習オーケストレーターは作らない。

### 4.5 教師フィルターとaugmentation

- 既存のHampel型スパイク判定と0.8 m上限は、教師のloss用マスクとして適用する。
- 判定はsplit・segment内で行い、別sessionや別の手の教師を参照しない。
- 将来の教師を使うフィルターはオフラインのラベル処理と明示し、
  Attentionやオンラインの有効性判断とは分離する。
- 評価ではフィルター後の集合に加えて、有限な教師があるフィルター前の集合も報告する。
  同じ集合で全方式を比較し、除外率・距離帯を示す。
- hflipはtrainだけに適用し、窓全体で統一する。
  既存の画像・pixel/normalized XY変換規則を共有し、Studentも反転画像で再推論する。
- 初期の動作確認はidentityだけでよい。本比較前にhflip対応を追加する。

## 5. 学習仕様

| 項目 | 初期設定 |
| --- | --- |
| 学習対象 | Temporalモデルのみ |
| Student | evalモード、勾配計算なし、推定値をキャッシュ |
| loss | 最終有効位置の深度に対するHuber loss |
| Huber delta | 0.01 mを初期候補とし、validationで確認 |
| optimizer | AdamW |
| learning_rate / weight_decay | 3e-4 / 1e-2 |
| batch_size / epochs | 128 / 最大50 |
| early stopping | validationの動画macro MAE、patience 8 |
| gradient clip | 1.0 |
| precision | 初版はfloat32 |
| seed | 初回固定、最終候補は3 seed |

上記は実験開始値であり、性能が確認された設定ではない。
初版は深度の回帰損失のみとし、追従に課題が残った場合に
「予測の時間差分を教師の時間差分へ合わせる補助損失」を比較する。
単に変化量を小さくする損失で、実際の動作まで抑えないようにする。

checkpointにはモデル構成、重み、特徴正規化、Studentとの対応、
履歴・リセット仕様、データ分割hash、学習設定と選択epochを保存する。
中断再開用にはoptimizer状態も保存する。
既存のStudent checkpoint formatは変更しない。

## 6. 逐次推論と欠落時の動作

`TemporalDepthPredictor`が最大T件の観測bufferを持つ。

1. 現在フレームのlandmarkとStudent深度を受け取る。
2. 学習データ生成と共通の規則で観測の有効性・履歴リセットを判定する。
3. 有効ならbufferへ追加し、共通処理で特徴・位置・paddingを作る。
4. Temporalモデルを実行して最後の有効位置の深度を返す。

- 履歴が1件でも短い窓として出力する。
- 現在観測が無効な場合はbufferをクリアし、出力を無効として理由を返す。
  初版では検出欠落区間の深度を外挿しない。
- Temporal出力が非有限・非正の場合は、有効なStudent深度へfallbackし、発生を記録する。
- 評価では補正前のraw出力とfallback後の出力を保存し、失敗件数を隠さない。
- 8〜16トークンの固定窓を毎回再計算する。初版はKV cacheを追加しない。
- 動画や対象の切替時には明示的な `reset()` を呼べるようにする。

## 7. 追加・変更するファイル

以下は実装予定。今回の作業では本計画書だけを追加する。

| ファイル | 責務 |
| --- | --- |
| `src/fingertip_depth/student_inference.py`（新規） | checkpoint読込と画像・landmark前処理の共通処理 |
| `src/fingertip_depth/temporal_dataset.py`（新規） | preparedと教師の結合、Studentキャッシュ、分割検証、特徴正規化、窓Dataset |
| `src/fingertip_depth/temporal_model.py`（新規） | モデル設定、causal Transformer、残差ヘッド |
| `src/fingertip_depth/temporal_training.py`（新規） | 学習設定、訓練・validation、checkpointとrun manifest |
| `src/fingertip_depth/temporal_inference.py`（新規） | 観測連続性判定、segment管理、窓生成の共通関数、逐次推論 |
| `src/fingertip_depth/temporal_evaluation.py`（新規） | 時系列再生、baseline比較、動画別指標とCSV |
| `scripts/build_temporal_dataset.py`（新規） | データ監査とキャッシュ生成CLI |
| `scripts/train_temporal_transformer.py`（新規） | 時系列モデルの学習CLI |
| `scripts/evaluate_temporal_transformer.py`（新規） | 比較評価CLI |
| `configs/temporal_training.toml`（新規） | sequence/session割当、入力manifest、Student対応、モデル・学習・連続性設定 |
| `src/fingertip_depth/student_training.py`（変更） | 画像前処理を共通関数へ委譲。既存挙動を維持 |
| `src/fingertip_depth/student_trajectory_demo.py`（変更） | 共通Studentローダーを利用。デモ固有処理は維持 |
| `tests/test_temporal_dataset.py`（新規） | 分割・欠落・教師マスク・augmentation |
| `tests/test_temporal_model.py`（新規） | 因果性・padding・ゼロ補正初期化 |
| `tests/test_temporal_training.py`（新規） | 小さな訓練とcheckpoint復元 |
| `tests/test_temporal_inference.py`（新規） | リセットと窓/逐次推論の一致 |
| `README.md`（変更） | 実行方法、入力・出力、評価上の注意 |

設定読込には標準のTOML機能を使い、CLIは既存と同じargparseで簡潔に実装する。
モデル・Datasetが描画デモやCLIをimportする構成を避ける。
共通化は実際に両経路で必要な処理に限定し、既存パイプライン全体の再設計は行わない。

## 8. 実装順序と完了条件

| 段階 | 実装・確認内容 | 完了条件 |
| --- | --- | --- |
| M0: データ監査 | Student checkpointの学習履歴、prepared/教師manifest、session割当、FPS・欠落・連続区間を確認 | 8/16フレーム窓数と短い窓数、split別件数、評価の独立性を記録 |
| M1: 観測キャッシュ | 共通Student推論、観測と教師の結合、segment生成、identityキャッシュ | 教師棄却フレームの有効観測が残り、timestampと元frameの対応が検証できる |
| M2: Datasetとモデル | 共通窓生成、正規化、padding、causalモデル | 未来遮断・padding不変性・初期Student一致が通る |
| M3: 学習経路 | Huber loss、validation、checkpoint、少量データでの訓練確認 | loss低下と保存/復元の一致。大規模学習前に配線を確認 |
| M4: 評価と逐次推論 | baseline、時系列再生、リセット、hflip/OOFによる本評価準備 | 同じ評価集合で指標を出し、逐次推論が窓評価と一致 |
| M5: 比較実験 | 履歴長比較、最終候補3 seed、独立testがあれば最終評価 | 精度・揺れ・追従・速度をまとめ、採否を判断 |

M0で独立したデータや必要な元記録が不足した場合は、不足項目を記録する。
M1〜M3の技術的な動作確認は可能な範囲で進め、
未実施の汎化評価を実施済みとして扱わない。

## 9. 評価設計

### 9.1 比較する方式

| 方式 | 目的 |
| --- | --- |
| Studentのみ | 現状の基準 |
| Student＋causal EMA | 簡単な平滑化に対する利点 |
| T=1の補正モデル | 時系列なしの追加回帰による効果 |
| T=4 / 8 / 16のTemporalモデル | 履歴の効果と必要長 |
| 深度履歴だけのTemporalモデル（追加比較） | landmark時系列の寄与 |

EMAの係数・履歴長・モデル設定はvalidationで選び、testで再調整しない。
初回はT=8と基準方式を比較し、有望なら履歴長を広げる。
全方式が同じStudent、現在フレーム、リセット規則、教師採否集合を使う。

### 9.2 指標と採用判断

- 深度: MAE、RMSE、p95絶対誤差、bias。全体microと動画macroを併記する。
- 動作: 連続した有効教師のあるframe間で深度変化量の誤差を測る。
- 静止: 事前に指定した静止区間の推定深度の標準偏差とframe間差分を測る。
- 追従: 指定した移動・反転区間で遅れをmsとframe数で報告する。
  疑似教師による遅れの測定は教師に対する相対評価と明記する。
- 頑健性: 短い履歴、急動作、再検出、複数手、距離帯別の誤差・有効率・リセット件数。
- 速度: Temporal部分とStudentを含む全体のbatch=1推論時間p50/p95、計測環境。
  CUDA計測では同期とwarmupを含める。

採用候補は動画macro MAEと静止時の揺れが改善し、
p95誤差・急動作への追従が大きく悪化しない構成とする。
速度・追従遅延の許容値は利用端末と目標FPSが決まった段階で固定し、
端末評価前にリアルタイム性能を達成したとは判断しない。
独立testで改善しない場合も結果を記録し、モデル採用と実装完了を区別する。

## 10. 必要な検証

テストは失敗時に実運用や評価を誤らせる境界へ絞る。

1. 因果性: evalモードで後続トークンだけを変更しても、先行位置の出力が変わらない。
   Student一致の初期状態では自明に通るため、補正ヘッドを非ゼロにして検証する。
2. padding: padding値を変更しても有効位置の出力が変わらず、有効長1でも有限値になる。
3. 初期状態: ゼロ初期化した補正ヘッドでは出力がStudent深度と一致する。
4. データ境界: session/split/segment/augmentation/foldをまたぐ窓を拒否する。
5. マスク分離: 教師だけを無効化しても入力履歴が変わらず、loss対象だけが変わる。
6. 逐次一致: 同じ観測列を逐次入力した出力と、同じ切り出し窓のbatch推論が一致する。
7. 保存復元: モデル・正規化・履歴設定・Studentの対応を復元し、同じ出力が得られる。
8. 共通化: 既存Studentの前処理とcheckpoint推論が変更前の挙動を保つ。

実装後のチェック例:

```bash
uv run --locked pytest tests/test_temporal_dataset.py tests/test_temporal_model.py tests/test_temporal_training.py tests/test_temporal_inference.py
uv run --locked pytest tests/test_student_training.py tests/test_student_trajectory_demo.py
uv run --locked ruff check .
uv run --locked ruff format --check src scripts tests
```

新しいテストファイルとCLIは実装予定であり、現時点では上記コマンドの新規部分は実行できない。
GPU学習を単体テストの必須条件にせず、causal mask等は小さなCPU入力で確認する。

## 11. 実行インターフェースと成果物

設定には、各sequenceのsession/split、prepared/teacher manifest、
Studentのrun manifest/checkpointとOOF対応、出力先を明示する。
既存Student用の設定とは別の `configs/temporal_training.toml` を設ける。

実装予定の実行順:

```bash
uv run --locked python scripts/build_temporal_dataset.py --config configs/temporal_training.toml
uv run --locked python scripts/train_temporal_transformer.py --config configs/temporal_training.toml
uv run --locked python scripts/evaluate_temporal_transformer.py --run-manifest outputs/phase9_temporal/<run_id>/run_manifest.json
```

`<run_id>`は生成されたrun名に置き換える。
Student選択や入力データの変更は明示的な新規キャッシュ・runとして扱う。

| 成果物 | 内容 |
| --- | --- |
| temporal dataset manifest / observations.jsonl | 元フレーム、推定深度、教師、分割、hash |
| best checkpoint / 再開用checkpoint | モデルと再現に必要な設定 |
| run_manifest.json | データ・Student・設定・コードと実行環境 |
| predictions.csv | frame別のStudent、Temporal raw、実際の出力、教師、採否・fallback |
| evaluation.json | 全体・動画別・距離別・動作別指標、件数、時間 |
| 深度時系列図 | Student・EMA・Temporal・教師の比較 |
| 結果レポート | 条件、疑似ラベル評価の範囲、比較結果、採用判断 |

## 12. 後続の拡張

初版の比較が終わってから、必要性に応じて次を扱う。

- StudentとTemporalモデルのend-to-end fine-tuning。
- 検出欠落中の外挿、複数手の追跡、不確実性の出力。
- 時間差分の補助損失や、より長い履歴。
- iPhone向け固定長Core ML変換、PyTorchとの数値一致、実機の遅延・消費電力。
- 実測深度を含む独立評価動画による絶対精度の確認。
