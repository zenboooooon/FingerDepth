# Monocular Fingertip Depth and Student Training

## Metric3Dの退避

Metric3Dによる推論経路は廃止しました。Metric3Dを呼び出すCLI、画像・動画パイプライン、サンプル評価スクリプトはありません。旧ソースは実行・importできないMarkdownとして [`archive/metric3d_retired.md`](archive/metric3d_retired.md) にまとめています。

`fingertip-depth phase1/phase2` と `scripts/evaluate_iphone_samples.py`、`scripts/evaluate_kitti_demo.py` は削除済みです。過去のMetric3D結果レポートは履歴資料として残っていますが、以後の学習経路からは呼び出されません。

## 動画を追加してStudentを学習

root環境と依存関係を分離したDepth Pro環境を準備します。

```bash
uv sync --locked
uv sync --locked --project environments/depth_pro
uv run --locked python scripts/download_hand_landmarker.py
```

学習動画を `data/training_videos/train/` に置きます。`validation/` はsequence-held-out評価用の固定集合として扱い、同じ撮影sessionのclipや再encodeをtrain/validationへ分けないでください。

```bash
cp /path/to/new_capture.MOV data/training_videos/train/new_capture.MOV
uv run --locked fingertip-train status
uv run --locked fingertip-train run
```

`fingertip-train run --dry-run` は実行予定を確認します。同じdatasetを明示的に再学習するときは `--force-train`、別設定を使うときは `--config path/to/config.toml` を指定します。既定では `.mov` / `.mp4` / `.m4v` を検出し、ハッシュを検証した成果物を再利用します。

処理は次の順です。

1. train/validation動画を検出し、動画内容からsequence IDを確定する。
2. root環境でPNGフレームとMediaPipe手指ランドマークを準備する。
3. 分離したDepth Pro環境で教師深度を生成する。
4. 動画sequence単位のsplitを保ってStudent用datasetを構築する。
5. Studentモデルを学習し、run manifestとcheckpointを保存する。

ラベル生成が中断された場合は同じ `fingertip-train run` を再実行します。検証済みの準備フレームとDepth Proのチェックポイント結果から再開します。動画、焦点距離、モデル、設定、実装が変わると、異なる進捗は再利用しません。最終cacheは成果物の検証後に公開されます。

既定焦点距離はiPhone実験に基づく36 mm相当の近似で、校正値ではありません。別のカメラやzoomでは `configs/training_pipeline.toml` の `video_overrides` に正しい35 mm相当値を指定してください。詳細は [training video guide](data/training_videos/README.md) を参照してください。

## 教師ラベルとStudent

Depth Proの `approx_focal` 条件から、人差し指先端（MediaPipe landmark 8）の単一画素深度を教師値として使います。これらは実測ground truthではなくpseudo-labelです。カメラ座標 `(X,Y,Z)` と軌跡成果物も作成します。

デフォルトのStudent入力はRGB画像と人差し指chain（landmark 5/6/7/8）の画像平面XYです。MediaPipeの相対 `z` はモデルに渡しません。学習datasetではtrain側だけを水平反転し、validationは反転しません。現在の学習設定では、教師深度の孤立した時系列スパイクと、教師深度が0.8 m以上の標本をtrain/validationの両方から除外します。

Phaseごとの手動コマンドは監査済みデータの再現や個別debug向けです。新しい動画の通常処理には `fingertip-train` を使います。

## 学習後

- `scripts/export_student_coreml.py` は検証済みcheckpointをCore MLへ変換します。
- `scripts/render_student_trajectory_demo.py` はStudentの予測深度から3D軌跡の可視化を作ります。
- `scripts/analyze_student_validation.py` は保存済み検証結果を分析します。

軌跡デモは可視化であり、ground-truth精度評価ではありません。現在のカメラ内部パラメータは近似値です。

## 実装範囲

- Depth Pro疑似ラベルの準備、検証、再開
- sequence単位splitとtrain-only水平反転によるdataset統合
- ViT画像特徴とXYランドマーク特徴を融合するsingle-frame Student
- Core ML変換とオフライン軌跡デモ
- 保存済みの別モデル比較・旧評価レポートの読み取り

ROI median / hand mask（Phase 3）、時系列ラベルfilter（Phase 4）、Temporal Transformer（Phase 9）は現在のStudent学習経路では使いません。

## Upstream licenses

- MediaPipe: Apache License 2.0。
- Depth ProとUniDepthの利用条件は各モデルのライセンスに従います。

## Phase 9: 指先深度の時系列補正

固定した単一フレームStudentの予測と、人差し指の5/6/7/8番landmarkのXYを入力に、直近8フレームの因果Transformerが現在の光軸方向深度［m］を補正します。`configs/temporal_training.toml` はtrain 6動画、validation 1動画を参照します。現在のStudent checkpointはこの7動画で学習または選択されているため、この設定による結果は**探索的評価**です。未知撮影に対する改善の証拠としては使えません。独立testとsession単位のOOF Student checkpointを用意してから本評価を行ってください。

```bash
uv run --locked python scripts/build_temporal_dataset.py --config configs/temporal_training.toml --audit-only
uv run --locked python scripts/build_temporal_dataset.py --config configs/temporal_training.toml --device cuda:0
uv run --locked python scripts/train_temporal_transformer.py --config configs/temporal_training.toml --device cuda:0 --num-workers 4
uv run --locked python scripts/evaluate_temporal_transformer.py --run-manifest outputs/phase9_temporal/runs/<run_id>/run_manifest.json --device cuda:0 --benchmark-full-pipeline
```

`--audit-only` はprepared・教師・checkpointの対応、分割、8/16フレーム候補数、Student学習集合との重複を表示します。GPUがなければ各CLIの`--device cpu`を使えます。キャッシュ生成は元動画の全フレームを基準にし、教師が棄却されたフレームも有効な観測として保持します。trainの水平反転には反転画像をStudentへ再入力します。キャッシュには入力と実装のハッシュを保存し、変更後の再利用を拒否します。入力や設定を変える場合は`[output].cache_dir`を新しい場所へ変更してください。

学習CLIの`--context-length 1|4|8|16`と`--seed`で比較用runを分けられます。学習結果は`[output].runs_dir/<run_id>`にbest/last checkpoint、履歴、run manifestを保存します。評価はvalidation動画を順に再生し、同じ有効フレームでStudent、causal EMA、Temporalの教師に対する誤差を比較します。EMA係数はvalidationの動画macro MAEで選びます。`evaluation_validation/`にはフレーム別CSV、集計JSON、深度時系列SVGを出力します。`--benchmark-full-pipeline`は画像読込・前処理・Student・Temporalのbatch=1遅延を測り、手検出は含みません。教師はDepth Proの疑似ラベルであり、実測深度の絶対精度ではありません。静止区間・反転区間を指定する注釈、独立testの測定は未実施です。

### Studentも更新する共同微調整

`configs/temporal_joint_finetune.toml` は上記の観測キャッシュとT=8 checkpointから開始し、Studentの画像ViT・融合部・深度headとTemporalを同時に更新します。学習では教師を除外した観測も履歴へ残し、画像から計算した現在のStudent深度をTemporalへ渡します。結果は独立testを伴わない探索実験です。

```bash
uv run --locked python scripts/train_joint_temporal.py --config configs/temporal_joint_finetune.toml --device cuda:0
uv run --locked python scripts/evaluate_joint_temporal.py --run-manifest outputs/phase9_temporal/joint_runs/<run_id>/run_manifest.json --device cuda:0
```

評価JSONとフレーム別CSVはrun内の`joint_evaluation_validation/`に保存します。元Student・EMAと再学習後Student・EMA・共同Temporalを同じ教師有効フレームで比較します。

6本のtrain動画で実行した結果は [共同微調整レポート](reports/phase9_temporal_joint_finetune_results.md) に記載しています。最良のepoch 3ではStudentの画像ViTも更新されました。validationでのMAEは再学習Student＋EMAが14.161 mm、共同Temporalが14.540 mmでした。共同Temporalによる追加改善は確認できていません。

### 既存重みを使わない共同学習

`configs/temporal_joint_random_mse.toml` ではStudentのViTとTemporalを新規生成し、StudentにMSEの補助損失を与えます。深度headの初期biasと入力正規化にはtrain教師の統計値だけを使います。観測キャッシュは同じ6 train/1 validationのフレームと疑似ラベルを再利用し、元Studentの重みを学習の初期値には使いません。

```bash
uv run --locked python scripts/train_joint_temporal.py --config configs/temporal_joint_random_mse.toml --device cuda:0
uv run --locked python scripts/evaluate_joint_temporal.py --run-manifest outputs/phase9_temporal/joint_runs/<run_id>/run_manifest.json --device cuda:0
```

Student単体をランダム初期値から学習する場合は、同じ6 train/1 validationのStudent datasetを使います。画像ViTも凍結しません。

```bash
uv run --locked python scripts/train_student_transformer.py \
  --dataset-manifest outputs/retrain_img6681_6682/dataset/dataset_manifest.json \
  --expected-dataset-manifest-sha256 0a1471a0e61a3abd983592b5021edaab0f927197590cb4ea8a94ff88c6c7f876 \
  --output-dir outputs/phase9_temporal/student_random_init_6train \
  --no-pretrained --epochs 40 --batch-size 32 \
  --encoder-learning-rate 0.0001 --head-learning-rate 0.0001 \
  --warmup-fraction 0.05 --early-stopping-patience 12 \
  --exclude-teacher-spikes --teacher-max-depth-m 0.8 \
  --precision float32 --seed 20261015 --device cuda:0
```

共同scratchは最良checkpointでもStudent予測がほぼ定数になり、共同Temporalのvalidation MAEは21.441 mmまたは22.698 mmでした。Student単体scratchは入力依存の深度を学習し、同一1,043標本でMAE 24.899 mmでした。設定・比較範囲は [ランダム初期値学習レポート](reports/phase9_temporal_random_initialization_results.md) を参照してください。
