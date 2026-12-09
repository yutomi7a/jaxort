# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "altair",
#     "jax",
#     "jax2onnx==0.19.1",
#     "onnx",
#     "onnxruntime",
#     "jaxort",
# ]
#
# [tool.uv.sources]
# jaxort = { path = "jaxort-0.3.1-py3-none-any.whl" }
# ///
#
# jaxort と jax2onnx をくらべる
#
# 同じ小さな関数（exp/sum、grad、vmap、ループ、cond、ループの微分、乱数）を
#   - 本物の JAX
#   - jax2onnx 0.19.1（JAX の jaxpr を ONNX に変換する）
#   - jaxort 0.3.1（JAX を使わずに Python の実行を記録して ONNX にし、onnxruntime で実行する）
# で計算し、ONNX のノード一覧と数値結果を並べる。
#
# wheel は git で管理していないので、先にプロジェクトのルートで作る:
#   uv build --wheel --out-dir test_scripts
#
# 実行方法（このファイルと jaxort-0.3.1-py3-none-any.whl を同じフォルダに置く）:
#   uvx marimo edit --sandbox compare_jaxort_jax2onnx.py
# または
#   uv run -p 3.14 --with marimo --with numpy --with pandas --with altair --with jax --with jax2onnx==0.19.1 \
#     --with onnx --with onnxruntime --with ./jaxort-0.3.1-py3-none-any.whl marimo edit compare_jaxort_jax2onnx.py
#
# 本物の JAX が必要なので、ブラウザ（WASM 版）では動かない。

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _(j2o_random_ops, jax, jaxort, mo, np, ort, pd, to_onnx):
    _key_spec = [jax.ShapeDtypeStruct((2,), np.uint32)]
    _model = to_onnx(lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (4,)), _key_spec, opset=21)
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    _jaxort_normal = jaxort.jit(lambda key_words: jaxort.random.normal(key_words, (4,)))
    _key0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))
    _key1 = np.asarray(jax.random.key_data(jax.random.PRNGKey(1)))
    _format = lambda values: np.array2string(np.asarray(values), precision=4)
    _rows = []
    for _label, _key in [("1回目 key0", _key0), ("2回目 key0", _key0), ("3回目 key1", _key1)]:
        _rows.append({"呼び出し": _label,
                      "jax2onnx (ONNX)": _format(_inference_session.run(None, {_inference_session.get_inputs()[0].name: _key})[0]),
                      "本物の JAX": _format(jax.random.normal(jax.random.wrap_key_data(_key), (4,))),
                      "jaxort": _format(_jaxort_normal(_key))})
    mo.vstack([
        mo.md(f"jax2onnx が書き出した演算: `{', '.join(j2o_random_ops)}`（key の入力はどこにもつながっていません）"),
        pd.DataFrame(_rows),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # jaxort と jax2onnx をくらべる

    どちらも「JAX のコードを ONNX にする」道具ですが、やっていることはまったく違います。

    | | **jax2onnx** | **jaxort** |
    |---|---|---|
    | ひとことで | 本物の JAX を使って ONNX ファイルを**書き出す変換器** | JAX がない環境で JAX の**ふりをして**、その場で ONNX を作って**実行するランタイム** |
    | 入口 | `jax.make_jaxpr` で作った jaxpr | Python の実行そのもの（`jnp.exp` などを自前の関数に差し替える） |
    | JAX 本体 | 必要（ブラウザでは動かない） | 不要（Pyodide で動く） |
    | ONNX の組み立て | `onnx` パッケージ | protobuf を手書き（`_onnx.py`） |
    | 実行 | しない（ファイルを渡して終わり） | onnxruntime / onnxruntime-web で実行して NumPy で返す |

    このノートブックでは、同じ小さな関数を **本物の JAX・jax2onnx・jaxort** の3つで計算して、
    ONNX のノード一覧と数値結果を見比べます。章立ては次のとおりです。

    1. 入口の違い（jaxpr と、jaxort が記録する値）
    2. トレースの仕組み（`Traced` と `ConstArray`、バッチ軸 B）
    3. 書き出しと実行
    4. 同じ関数での比較（ノード一覧・数値）
    5. 乱数（jax2onnx の issue #11 と jaxort の threefry）
    6. まとめ
    """)


@app.cell
def _():
    import collections
    from importlib import metadata

    import altair as alt
    import jax
    import jax.numpy as jnp
    import marimo as mo
    import numpy as np
    import onnx
    import onnxruntime as ort
    import pandas as pd
    from jax import lax
    from jax2onnx import to_onnx

    import jaxort
    import jaxort.numpy as jaxort_np  # jaxort 版の jax.numpy（本物の jnp と区別するため jaxort_np と呼ぶ）

    ort.set_default_logger_severity(3)  # onnxruntime の警告ログ（使われない初期値の削除など）を出さない
    return (
        alt,
        collections,
        jax,
        jaxort,
        jnp,
        lax,
        metadata,
        mo,
        np,
        onnx,
        jaxort_np,
        ort,
        pd,
        to_onnx,
    )


@app.cell(hide_code=True)
def _(jax, metadata, mo, onnx, ort):
    mo.md(f"""
    使っているバージョン: JAX {jax.__version__} / jax2onnx {metadata.version("jax2onnx")} /
    jaxort {metadata.version("jaxort")} / onnx {onnx.__version__} / onnxruntime {ort.__version__}
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. 入口の違い

    **jax2onnx** は、まず本物の JAX に関数をトレースさせて **jaxpr**（JAX の中間表現）を作ります。
    そのあと jaxpr の命令（プリミティブ）を1つずつ、プラグインで ONNX ノードに置き換えます。
    下は `jnp.exp(x).sum()` の jaxpr です。`exp` と `reduce_sum` の2命令だけです。
    """)


@app.cell
def _(jax, jnp, np):
    sample_vector = np.linspace(-1, 1, 5, dtype=np.float32)
    jax.make_jaxpr(lambda values: jnp.exp(values).sum())(sample_vector)
    return (sample_vector,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **jaxort** は JAX をまったく使いません。`jaxort.numpy.exp` などは jaxort 自身の関数で、
    呼ばれるたびに ONNX ノードを1つ記録します。つまり「Python が実際に実行した順番」がそのままグラフになります。

    memo-lang のように中で `import jax` するライブラリには、`jaxort.install()` を先に呼びます。
    これで `sys.modules["jax"]` などが jaxort に差し替わり、memo はそれと知らずに jaxort を使います
    （このノートブックでは本物の JAX と並べたいので `install()` は呼ばず、`import jaxort` で直接使います）。
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. トレースの仕組み

    関数の中で値がどう見えているかを、両方で覗いてみます。

    - 本物の JAX の `jit` の中では、引数も定数もすべて **tracer** です。
    - jaxort では値が2種類に分かれます。
        - **`Traced`**（traced）: 引数に依存する値。ONNX ノードとして記録されます。
        - **`ConstArray`**（constant array）: 引数に依存しない値。NumPy でその場で計算され、ONNX には定数として入ります。

    memo のモデルでは、ドメインや定数の表の計算が `ConstArray` 側で済むので、ONNX のグラフが小さくなります。
    """)


@app.cell
def _(jax, jaxort, jnp, np, jaxort_np, pd):
    def _probe(name, array_module, jit):
        seen = []

        def probed(values):
            constant = array_module.arange(3.0)
            for label, item in [("引数 values", values), ("定数 arange(3.0)", constant), ("values + 定数", values + constant), ("定数 * 2", constant * 2)]:
                seen.append({"実装": name, "値": label, "型": type(item).__name__, "repr": repr(item)[:60]})
            return (values + constant).sum()

        jit(probed)(np.ones(3, np.float32))
        return seen

    probe_table = pd.DataFrame(_probe("JAX の jit", jnp, jax.jit) + _probe("jaxort の jit", jaxort_np, jaxort.jit))
    probe_table  # noqa: B018  (marimo displays the last expression)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `Traced(x0, (3,), float32)` のように、jaxort の `Traced` は ONNX のテンソル名・形・型だけを持つ入れ物です。
    `values + 定数` は新しいノード（`v2` など）として記録され、`定数 * 2` は `ConstArray` のまま NumPy で計算されています。

    ### バッチ軸 B

    jaxort が記録する値は、すべて先頭に**バッチ軸 B** を持ちます。下は同じ `jnp.exp(x).sum()` を
    両方で ONNX にしたときの入出力の形です。jax2onnx は形がそのまま、jaxort は先頭に `B` がつきます。

    このおかげで jaxort の `vmap` は「写像する軸を B に畳み込んで1回実行する」だけで済みます
    （jax2onnx は vmap を JAX に任せ、JAX がバッチ化した jaxpr をそのまま変換します）。
    """)


@app.cell
def _(jax, jaxort, jnp, onnx, jaxort_np, pd, to_onnx, sample_vector):
    def io_shapes(model):
        rows = []
        for kind, value_infos in [("入力", model.graph.input), ("出力", model.graph.output)]:
            for info in value_infos:
                dims = [dim.dim_param or str(dim.dim_value) for dim in info.type.tensor_type.shape.dim]
                rows.append({"種類": kind, "名前": info.name, "形": "(" + ", ".join(dims) + ")"})
        return rows

    _jax2onnx_model = to_onnx(lambda values: jnp.exp(values).sum(), [jax.ShapeDtypeStruct(sample_vector.shape, sample_vector.dtype)])
    _jaxort_model = onnx.load_from_string(jaxort.jit(lambda values: jaxort_np.exp(values).sum()).export_onnx(sample_vector))
    pd.DataFrame([{"実装": "jax2onnx", **row} for row in io_shapes(_jax2onnx_model)]
                 + [{"実装": "jaxort", **row} for row in io_shapes(_jaxort_model)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. 書き出しと実行

    - **jax2onnx** は `onnx` パッケージの `ModelProto` を返します。実行はしません。
      ファイルに保存して、別の場所（onnxruntime-web など）で読み込んで使います。
    - **jaxort** は `onnx` パッケージを使わずに protobuf のバイト列を手書きで作ります（Pyodide に `onnx` がないため）。
      作ったモデルはその場で onnxruntime に読み込み、実行し、結果を NumPy 配列で返します。
      同じ引数の形で2回目以降に呼ぶと、記録済みのセッションを使い回します。

    下のセルでは、jaxort が手書きしたバイト列を `onnx` パッケージで読み直して検査し、
    `jaxort.STATS`（記録した回数・実行した回数）が呼び出しでどう増えるかを見ます。
    """)


@app.cell
def _(jaxort, np, onnx, jaxort_np, pd):
    _before = dict(jaxort.STATS)
    _sum_exp = jaxort.jit(lambda values: jaxort_np.exp(values).sum())
    _result1 = _sum_exp(np.array([0.0, 1.0], np.float32))   # 1回目: 記録して実行
    _result2 = _sum_exp(np.array([2.0, 3.0], np.float32))   # 2回目: 同じ形なので実行だけ
    _result3 = _sum_exp(np.zeros(4, np.float32))            # 形が変わったので記録し直す
    _after = dict(jaxort.STATS)

    _model_bytes = _sum_exp.export_onnx(np.zeros(2, np.float32))
    _model = onnx.load_from_string(_model_bytes)
    onnx.checker.check_model(_model)  # 手書きの protobuf が正しい ONNX であることの確認

    pd.DataFrame([
        {"項目": "ONNX のバイト数", "値": len(_model_bytes)},
        {"項目": "IR バージョン / opset", "値": f"{_model.ir_version} / {_model.opset_import[0].version}"},
        {"項目": "onnx.checker", "値": "OK"},
        {"項目": "3回呼んで増えた記録回数 (traces)", "値": _after["traces"] - _before["traces"]},
        {"項目": "3回呼んで増えた実行回数 (runs)", "値": _after["runs"] - _before["runs"]},
        {"項目": "結果", "値": f"{float(_result1):.4f}, {float(_result2):.4f}, {float(_result3):.4f}"},
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. 同じ関数での比較

    次の関数を、JAX 版（`jnp`, `jax.lax`）と jaxort 版（`jaxort_np`, `jaxort.lax`）で同じ形に書いて比べます。

    | 名前 | 内容 | 見どころ |
    |---|---|---|
    | exp/sum | `exp(x).sum()` | どちらも `Exp` と `ReduceSum` だけ |
    | grad | `grad(exp(x).sum())` | jax2onnx は JAX が微分した後の jaxpr を変換。jaxort は記録したグラフを自前で逆にたどる |
    | vmap | `vmap(exp(x).sum())` | jaxort は軸を B に畳む `Reshape` が入る |
    | ループ | `fori_loop` を10回 | どちらも ONNX の `Loop` |
    | cond | `cond(x.sum() > 0, exp, neg)` | jax2onnx は `If`、jaxort は両方計算して `Where` |
    | ループの微分 | `grad(fori_loop(...).sum())` | jaxort は逆向きの `Loop` を組む |
    | 乱数 | `random.normal(key, (4,))` | 5章で詳しく |

    jaxort の数値は、jaxort が作った ONNX を onnxruntime で直接実行して求めています（`jaxort.jit` で呼んだ結果と同じです）。
    """)


@app.cell
def _(jax, jaxort, jnp, lax, np, jaxort_np):
    input_vector = np.linspace(-1, 1, 5, dtype=np.float32)
    input_matrix = np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3)
    key0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))

    def _sum_exp_jax(values):
        return jnp.exp(values).sum()

    def _sum_exp_jaxort(values):
        return jaxort_np.exp(values).sum()

    def _loop_jax(values):
        return lax.fori_loop(0, 10, lambda index, state: state * 0.9 + jnp.sin(state), values)

    def _loop_jaxort(values):
        return jaxort.lax.fori_loop(0, 10, lambda index, state: state * 0.9 + jaxort_np.sin(state), values)

    # 各ケース: (JAX 版, jaxort 版, 引数, jax2onnx の opset)
    # 乱数だけ opset 21 にする（opset 22 以降の RandomNormal は onnxruntime に実装がない）
    cases = {
        "exp/sum": (_sum_exp_jax, _sum_exp_jaxort, (input_vector,), None),
        "grad": (jax.grad(_sum_exp_jax), jaxort.grad(_sum_exp_jaxort), (input_vector,), None),
        "vmap": (jax.vmap(_sum_exp_jax), jaxort.vmap(_sum_exp_jaxort), (input_matrix,), None),
        "ループ": (_loop_jax, _loop_jaxort, (input_vector,), None),
        "cond": (lambda values: lax.cond(values.sum() > 0, jnp.exp, lambda operand: -operand, values),
                 lambda values: jaxort.lax.cond(values.sum() > 0, jaxort_np.exp, lambda operand: -operand, values), (input_vector,), None),
        "ループの微分": (jax.grad(lambda values: _loop_jax(values).sum()), jaxort.grad(lambda values: _loop_jaxort(values).sum()), (input_vector,), None),
        "乱数": (lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (4,)),
                 lambda key_words: jaxort.random.normal(key_words, (4,)), (key0,), 21),
    }
    return (cases,)


@app.cell
def _(cases, collections, jax, jaxort, np, onnx, ort, to_onnx):
    def walk(graph, where="メイン"):
        """ONNX グラフのノードを、Loop や If の中（サブグラフ）まで含めて列挙する。"""
        for node in graph.node:
            yield where, node
            for attribute in node.attribute:
                subgraphs = [attribute.g] if attribute.type == onnx.AttributeProto.GRAPH else list(attribute.graphs)
                for subgraph in subgraphs:
                    yield from walk(subgraph, f"{where} › {node.op_type}.{attribute.name}")

    def run_onnx(model_bytes, args):
        inference_session = ort.InferenceSession(model_bytes)
        return inference_session.run(None, {info.name: arg for info, arg in zip(inference_session.get_inputs(), args)})[0]

    def compare(name):
        jax_func, jaxort_func, args, opset = cases[name]
        outcome = {"ref": np.asarray(jax.jit(jax_func)(*args))}
        # jax2onnx: 本物の JAX から ONNX を書き出し、onnxruntime で実行
        try:
            export_kwargs = {} if opset is None else {"opset": opset}
            exported = to_onnx(jax_func, [jax.ShapeDtypeStruct(arg.shape, arg.dtype) for arg in args], **export_kwargs)
            outcome["jax2onnx"] = {"model": exported, "bytes": len(exported.SerializeToString()),
                               "value": run_onnx(exported.SerializeToString(), args), "error": None}
        except Exception as error:  # noqa: BLE001
            outcome["jax2onnx"] = {"model": None, "bytes": None, "value": None, "error": f"{type(error).__name__}: {error}"}
        # jaxort: その場で記録した ONNX を取り出し、バッチ軸 B=1 をつけて onnxruntime で実行
        try:
            recorded_bytes = jaxort.jit(jaxort_func).export_onnx(*args)
            outcome["jaxort"] = {"model": onnx.load_from_string(recorded_bytes), "bytes": len(recorded_bytes),
                             "value": run_onnx(recorded_bytes, [arg[None] for arg in args])[0], "error": None}
        except Exception as error:  # noqa: BLE001
            outcome["jaxort"] = {"model": None, "bytes": None, "value": None, "error": f"{type(error).__name__}: {error}"}
        return outcome

    results = {name: compare(name) for name in cases}

    def op_counts(model):
        return collections.Counter(node.op_type for _, node in walk(model.graph))

    return op_counts, results, walk


@app.cell
def _(mo, np, op_counts, pd, results):
    def _row(name, impl, outcome, expected):
        if outcome["error"]:
            return {"関数": name, "実装": impl, "ノード数": None, "演算の種類": "（書き出せない）",
                    "バイト数": None, "JAX との最大誤差": None, "備考": outcome["error"][:90]}
        counts = op_counts(outcome["model"])
        max_error = float(np.max(np.abs(np.asarray(outcome["value"], np.float64) - expected)))
        return {"関数": name, "実装": impl, "ノード数": sum(counts.values()),
                "演算の種類": ", ".join(f"{op_type}×{count}" if count > 1 else op_type for op_type, count in sorted(counts.items(), key=lambda entry: -entry[1])),
                "バイト数": outcome["bytes"], "JAX との最大誤差": max_error, "備考": ""}

    summary = pd.DataFrame([
        _row(name, impl, result[impl], np.asarray(result["ref"], np.float64))
        for name, result in results.items() for impl in ("jax2onnx", "jaxort")
    ])
    mo.ui.table(summary, selection=None, page_size=len(summary))
    return (summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ノード数は `Loop` や `If` の中のサブグラフも含めて数えています。下のグラフは同じ表を棒グラフにしたものです
    （書き出せなかったものは棒がありません）。乱数の jaxort はノード数が多いですが、これは threefry を
    uint32 の足し算・XOR・シフトで組み立てているためです（5章）。
    """)


@app.cell
def _(alt, cases, summary):
    alt.Chart(summary.dropna(subset=["ノード数"])).mark_bar().encode(
        y=alt.Y("関数:N", sort=list(cases), title=None),
        yOffset=alt.YOffset("実装:N"),
        x=alt.X("ノード数:Q", scale=alt.Scale(type="symlog"), title="ノード数（対数目盛り）"),
        color=alt.Color("実装:N", title="実装",
                        scale=alt.Scale(domain=["jaxort", "jax2onnx"], range=["#4c78a8", "#f58518"])),
        tooltip=["関数", "実装", "ノード数", "演算の種類", "JAX との最大誤差"],
    ).properties(width=520, height=320, title="同じ関数から作られる ONNX のノード数")


@app.cell(hide_code=True)
def _(cases, mo):
    case_picker = mo.ui.dropdown(options=list(cases), value="grad", label="ノード一覧を見る関数")
    mo.md(f"""
    ### ノード一覧を並べて見る

    {case_picker}
    """)
    return (case_picker,)


@app.cell
def _(case_picker, mo, np, pd, results, walk):
    def node_table(outcome):
        if outcome["error"]:
            return mo.callout(mo.md(f"書き出せませんでした。\n\n`{outcome['error'][:400]}`"), kind="danger")
        rows = [{"場所": where, "op": node.op_type, "入力": ", ".join(node.input), "出力": ", ".join(node.output)}
                for where, node in walk(outcome["model"].graph)]
        return mo.ui.table(pd.DataFrame(rows), selection=None, page_size=15)

    def value_text(values):
        return "—" if values is None else np.array2string(np.asarray(values), precision=6, suppress_small=True)

    _result = results[case_picker.value]
    mo.vstack([
        mo.md(f"**本物の JAX の結果**: `{value_text(_result['ref'])}`"),
        mo.hstack([
            mo.vstack([mo.md(f"**jax2onnx** の結果: `{value_text(_result['jax2onnx']['value'])}`"), node_table(_result["jax2onnx"])]),
            mo.vstack([mo.md(f"**jaxort** の結果: `{value_text(_result['jaxort']['value'])}`"), node_table(_result["jaxort"])]),
        ], widths="equal", gap=1, align="start"),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 読みどころ

    - **grad**: jax2onnx は JAX が微分を済ませた jaxpr（`exp(x) * 1` に相当）を変換するので `Exp` と `Mul` だけです。
      jaxort は先に元の関数（`Exp` → `ReduceSum`）を記録し、そのグラフを逆にたどって
      `ReduceSum` の逆（`Expand`）と `Exp` の逆（`Mul`）を足します。元の関数のノードが残るので少し多くなります。
    - **vmap**: jax2onnx は JAX がバッチ化した `ReduceSum(axis=1)` をそのまま変換します。
      jaxort は入力 `(B, 4, 3)` を `Reshape` で `(B·4, 3)` に畳み、1回計算して `(B, 4)` に戻します。
    - **ループ**: どちらも1個の `Loop` になります（中身は「場所」の列で `Loop.body` と表示されます）。
    - **cond**: jax2onnx は ONNX の `If` で片方だけ計算します。jaxort は両方の分岐を計算して `Where` で選びます。
      これは vmap した JAX の `cond` と同じ振る舞いで、B 個の点で分岐先が違っても1回で計算できます。
    - **ループの微分**: jax2onnx 0.19.1 は `fori_loop` の微分を書き出せません（`lax.scan` にしても
      「Reverse scan is not supported」で止まります）。jaxort は各回の値を計算し直しながら、逆向きの `Loop` で勾配を流します。
      HMC のリープフロッグのように「微分をループの中で使う」場合はどちらも書き出せますが、「ループ全体を微分する」のは jaxort だけです。
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. 乱数

    JAX の乱数は **key** で決まります。同じ key なら毎回同じ値、違う key なら違う値です。

    - **jax2onnx 0.19.1** は `jax.random.normal` を ONNX の `RandomNormal` 演算に置き換えます。
      この演算は key を受け取らないので、**key を無視**して onnxruntime の乱数を返します（[issue #11](https://github.com/enpasos/jax2onnx/issues/11)）。
      さらに opset 22 以降の `RandomNormal` は onnxruntime に実装がないので、ここでは opset 21 で書き出しています。
    - **jaxort** は JAX と同じ **threefry2x32** を uint32 の足し算・XOR・シフトで組み立てるので、JAX と同じ乱数列になります。
      `bits` / `uniform` などはビット単位で一致し、`normal` は逆誤差関数の計算の丸めで 1e-5 程度ずれることがあります。

    下のスライダーで seed を変えて、同じ key で3つの実装を比べます。
    """)


@app.cell(hide_code=True)
def _(mo):
    seed = mo.ui.slider(0, 100, value=0, label="seed", show_value=True)
    sample_count = mo.ui.slider(50, 1000, step=50, value=300, label="サンプル数", show_value=True)
    mo.hstack([seed, sample_count], justify="start", gap=2)
    return sample_count, seed


@app.cell
def _(jax, jaxort, sample_count, np, ort, seed, to_onnx):
    _count = sample_count.value
    key = np.asarray(jax.random.key_data(jax.random.PRNGKey(seed.value)))
    _key_spec = [jax.ShapeDtypeStruct((2,), np.uint32)]

    normal_jax = np.asarray(jax.random.normal(jax.random.wrap_key_data(key), (_count,)))
    _model = to_onnx(lambda key_words: jax.random.normal(jax.random.wrap_key_data(key_words), (_count,)), _key_spec, opset=21)
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    normal_j2o = _inference_session.run(None, {_inference_session.get_inputs()[0].name: key})[0]
    normal_jaxort = np.asarray(jaxort.jit(lambda key_words: jaxort.random.normal(key_words, (_count,)))(key))
    j2o_random_ops = sorted({node.op_type for node in _model.graph.node})
    return j2o_random_ops, normal_j2o, normal_jax, normal_jaxort


@app.cell
def _(alt, mo, normal_j2o, normal_jax, normal_jaxort, np, pd):
    _samples_frame = pd.concat([
        pd.DataFrame({"JAX の値": normal_jax, "その実装の値": normal_jaxort, "実装": "jaxort"}),
        pd.DataFrame({"JAX の値": normal_jax, "その実装の値": normal_j2o, "実装": "jax2onnx"}),
    ])
    _diagonal = alt.Chart(pd.DataFrame({"a": [-4, 4]})).mark_line(color="gray", strokeDash=[4, 4]).encode(
        x=alt.X("a:Q", title="JAX の値"), y=alt.Y("a:Q", title=None))

    def _panel(impl, color):
        points = alt.Chart(_samples_frame[_samples_frame["実装"] == impl]).mark_circle(size=18, opacity=0.6, color=color).encode(
            x=alt.X("JAX の値:Q", scale=alt.Scale(domain=[-4, 4])),
            y=alt.Y("その実装の値:Q", scale=alt.Scale(domain=[-4, 4]), title=f"{impl} の値"),
            tooltip=["実装", "JAX の値", "その実装の値"],
        )
        return (_diagonal + points).properties(width=260, height=260, title=impl)

    _chart = alt.hconcat(_panel("jaxort", "#4c78a8"), _panel("jax2onnx", "#f58518")).properties(
        title="同じ key で引いた正規乱数: JAX の値（横軸）と各実装の値（縦軸）")
    mo.vstack([
        _chart,
        mo.md(f"""
        - jaxort: 対角線の上に乗る（JAX との最大誤差 {np.max(np.abs(normal_jaxort - normal_jax)):.2e}）
        - jax2onnx: 対角線と無関係に散らばる（JAX との最大誤差 {np.max(np.abs(normal_j2o - normal_jax)):.2f}）
        """),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### key を無視していることの確認

    jax2onnx の書き出したモデルに、key0・key0・key1 の順で3回 key を渡します。
    JAX なら1回目と2回目は同じ値、3回目だけ違う値になるはずです。
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### jax2onnx でも threefry を手で書けば一致する

    問題は jax2onnx の `jax.random` の変換規則にあるだけで、ONNX そのものの限界ではありません。
    jaxort と同じように threefry2x32 を uint32 演算で書けば、jax2onnx でも JAX とビット単位で一致します。
    下は `split` → `fold_in` → `bits` を手書きして jax2onnx で書き出し、`jax.random` と比べたものです
    （プロジェクトの `jax2onnx-proposal/threefry_in_jax2onnx.py` と同じ内容で、jax2onnx への提案の出発点です）。
    """)


@app.cell
def _(jax, jnp, lax, np, ort, pd, to_onnx):
    _ROT = ((13, 15, 26, 6), (17, 29, 16, 24))

    def _rotate_left(word, distance):
        return lax.shift_left(word, jnp.uint32(distance)) | lax.shift_right_logical(word, jnp.uint32(32 - distance))

    def threefry(key0, key1, word0, word1):
        key_schedule = [key0, key1, key0 ^ key1 ^ jnp.uint32(0x1BD11BDA)]
        word0 = word0 + key_schedule[0]
        word1 = word1 + key_schedule[1]
        for group in range(5):
            for rotation in _ROT[group % 2]:
                word0 = word0 + word1
                word1 = _rotate_left(word1, rotation)
                word1 = word0 ^ word1
            word0 = word0 + key_schedule[(group + 1) % 3]
            word1 = word1 + key_schedule[(group + 2) % 3] + jnp.uint32(group + 1)
        return word0, word1

    def _bits32(key, count):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((count,), np.uint32), np.arange(count, dtype=np.uint32))
        return bits0 ^ bits1

    def _split2(key):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
        return jnp.stack([bits0, bits1], -1)

    def _fold_in(key, distance):
        bits0, bits1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), distance, np.uint32))
        return jnp.stack([bits0[0], bits1[0]])

    def _handmade(key):
        return _bits32(_fold_in(_split2(key)[1], 7), 8)

    def _reference(key):
        wrapped_key = jax.random.wrap_key_data(key)
        return jax.random.bits(jax.random.fold_in(jax.random.split(wrapped_key)[1], 7), (8,))

    _model = to_onnx(_handmade, [jax.ShapeDtypeStruct((2,), jnp.uint32)])
    _inference_session = ort.InferenceSession(_model.SerializeToString())
    _rows = []
    for _seed in (0, 1, 42, 2**31 - 1):
        _key_words = np.asarray(jax.random.key_data(jax.random.PRNGKey(_seed)))
        _actual = _inference_session.run(None, {_inference_session.get_inputs()[0].name: _key_words})[0]
        _rows.append({"seed": _seed, "ONNX (手書き threefry)": str(_actual[:3]) + " …",
                      "jax.random.bits": str(np.asarray(_reference(_key_words))[:3]) + " …",
                      "8個すべて一致": bool(np.array_equal(_actual, np.asarray(_reference(_key_words))))})
    pd.DataFrame(_rows)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. まとめ

    | | jax2onnx 0.19.1 | jaxort 0.3.1 |
    |---|---|---|
    | 何をするか | JAX → ONNX ファイルの変換 | JAX の代役として記録と実行を両方する |
    | JAX 本体 | 必要 | 不要（ブラウザで動く） |
    | 定数の扱い | jaxpr の定数がそのまま入る | 引数に依存しない値は NumPy で先に計算（`ConstArray`） |
    | vmap | JAX がバッチ化した jaxpr を変換 | 軸をバッチ軸 B に畳んで1回実行 |
    | 微分 | JAX が微分した後の jaxpr を変換（ループ全体の微分は不可） | 記録したグラフを自前で逆にたどる（`fori_loop` / `scan` の微分も可） |
    | cond | `If`（片方だけ計算） | 両方計算して `Where` |
    | 乱数 | key を無視した `RandomNormal` など（issue #11） | threefry で JAX と同じ乱数列 |
    | グラフの大きさ | ノード数は少なめ（微分では特に） | 微分では元の関数のノードも残るのでノード数は多め。ただしバイト数は小さいことが多い |

    使い分けとしては、**決まったモデルを前もって書き出して配る**なら jax2onnx、
    **受講者が書き換えたコード（memo のモデルなど）をブラウザでその場で動かす**なら jaxort、という関係になります。
    """)


if __name__ == "__main__":
    app.run()
