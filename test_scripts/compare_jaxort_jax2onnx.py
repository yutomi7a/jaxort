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
# jaxort = { path = "jaxort-0.3.0-py3-none-any.whl" }
# ///
#
# jaxort と jax2onnx をくらべる
#
# 同じ小さな関数（exp/sum、grad、vmap、ループ、cond、ループの微分、乱数）を
#   - 本物の JAX
#   - jax2onnx 0.19.1（JAX の jaxpr を ONNX に変換する）
#   - jaxort 0.3.0（JAX を使わずに Python の実行を記録して ONNX にし、onnxruntime で実行する）
# で計算し、ONNX のノード一覧と数値結果を並べる。
#
# 実行方法（このファイルと jaxort-0.3.0-py3-none-any.whl を同じフォルダに置く）:
#   uvx marimo edit --sandbox compare_jaxort_jax2onnx.py
# または
#   uv run -p 3.14 --with marimo --with numpy --with pandas --with altair --with jax --with jax2onnx==0.19.1 \
#     --with onnx --with onnxruntime --with ./jaxort-0.3.0-py3-none-any.whl marimo edit compare_jaxort_jax2onnx.py
#
# 本物の JAX が必要なので、ブラウザ（WASM 版）では動かない。

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _(j2o_random_ops, jax, jaxort, mo, np, ort, pd, to_onnx):
    _spec = [jax.ShapeDtypeStruct((2,), np.uint32)]
    _m = to_onnx(lambda k: jax.random.normal(jax.random.wrap_key_data(k), (4,)), _spec, opset=21)
    _sess = ort.InferenceSession(_m.SerializeToString())
    _fo = jaxort.jit(lambda k: jaxort.random.normal(k, (4,)))
    _k0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))
    _k1 = np.asarray(jax.random.key_data(jax.random.PRNGKey(1)))
    _fmt = lambda v: np.array2string(np.asarray(v), precision=4)
    _rows = []
    for _label, _k in [("1回目 key0", _k0), ("2回目 key0", _k0), ("3回目 key1", _k1)]:
        _rows.append({"呼び出し": _label,
                      "jax2onnx (ONNX)": _fmt(_sess.run(None, {_sess.get_inputs()[0].name: _k})[0]),
                      "本物の JAX": _fmt(jax.random.normal(jax.random.wrap_key_data(_k), (4,))),
                      "jaxort": _fmt(_fo(_k))})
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
    2. トレースの仕組み（`T` と `CArr`、バッチ軸 B）
    3. 書き出しと実行
    4. 同じ関数での比較（ノード一覧・数値）
    5. 乱数（jax2onnx の issue #11 と jaxort の threefry）
    6. まとめ
    """)


@app.cell
def _():
    import collections
    import importlib.metadata as md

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
    import jaxort.numpy as onp  # jaxort 版の jax.numpy（本物の jnp と区別するため onp と呼ぶ）

    ort.set_default_logger_severity(3)  # onnxruntime の警告ログ（使われない初期値の削除など）を出さない
    return (
        alt,
        collections,
        jax,
        jaxort,
        jnp,
        lax,
        md,
        mo,
        np,
        onnx,
        onp,
        ort,
        pd,
        to_onnx,
    )


@app.cell(hide_code=True)
def _(jax, md, mo, onnx, ort):
    mo.md(f"""
    使っているバージョン: JAX {jax.__version__} / jax2onnx {md.version("jax2onnx")} /
    jaxort {md.version("jaxort")} / onnx {onnx.__version__} / onnxruntime {ort.__version__}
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
    x5 = np.linspace(-1, 1, 5, dtype=np.float32)
    jax.make_jaxpr(lambda x: jnp.exp(x).sum())(x5)
    return (x5,)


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
        - **`T`**（traced）: 引数に依存する値。ONNX ノードとして記録されます。
        - **`CArr`**（constant array）: 引数に依存しない値。NumPy でその場で計算され、ONNX には定数として入ります。

    memo のモデルでは、ドメインや定数の表の計算が `CArr` 側で済むので、ONNX のグラフが小さくなります。
    """)


@app.cell
def _(jax, jaxort, jnp, np, onp, pd):
    def _probe(name, xp, jit):
        seen = []

        def f(x):
            c = xp.arange(3.0)
            for label, v in [("引数 x", x), ("定数 arange(3.0)", c), ("x + 定数", x + c), ("定数 * 2", c * 2)]:
                seen.append({"実装": name, "値": label, "型": type(v).__name__, "repr": repr(v)[:60]})
            return (x + c).sum()

        jit(f)(np.ones(3, np.float32))
        return seen

    probe_table = pd.DataFrame(_probe("JAX の jit", jnp, jax.jit) + _probe("jaxort の jit", onp, jaxort.jit))
    probe_table  # noqa: B018  (marimo displays the last expression)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `T(x0, (3,), float32)` のように、jaxort の `T` は ONNX のテンソル名・形・型だけを持つ入れ物です。
    `x + 定数` は新しいノード（`v2` など）として記録され、`定数 * 2` は `CArr` のまま NumPy で計算されています。

    ### バッチ軸 B

    jaxort が記録する値は、すべて先頭に**バッチ軸 B** を持ちます。下は同じ `jnp.exp(x).sum()` を
    両方で ONNX にしたときの入出力の形です。jax2onnx は形がそのまま、jaxort は先頭に `B` がつきます。

    このおかげで jaxort の `vmap` は「写像する軸を B に畳み込んで1回実行する」だけで済みます
    （jax2onnx は vmap を JAX に任せ、JAX がバッチ化した jaxpr をそのまま変換します）。
    """)


@app.cell
def _(jax, jaxort, jnp, onnx, onp, pd, to_onnx, x5):
    def io_shapes(model):
        rows = []
        for kind, vs in [("入力", model.graph.input), ("出力", model.graph.output)]:
            for v in vs:
                dims = [d.dim_param or str(d.dim_value) for d in v.type.tensor_type.shape.dim]
                rows.append({"種類": kind, "名前": v.name, "形": "(" + ", ".join(dims) + ")"})
        return rows

    _m_j2o = to_onnx(lambda x: jnp.exp(x).sum(), [jax.ShapeDtypeStruct(x5.shape, x5.dtype)])
    _m_ort = onnx.load_from_string(jaxort.jit(lambda x: onp.exp(x).sum()).export_onnx(x5))
    pd.DataFrame([{"実装": "jax2onnx", **r} for r in io_shapes(_m_j2o)]
                 + [{"実装": "jaxort", **r} for r in io_shapes(_m_ort)])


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
def _(jaxort, np, onnx, onp, pd):
    _before = dict(jaxort.STATS)
    _f = jaxort.jit(lambda x: onp.exp(x).sum())
    _r1 = _f(np.array([0.0, 1.0], np.float32))   # 1回目: 記録して実行
    _r2 = _f(np.array([2.0, 3.0], np.float32))   # 2回目: 同じ形なので実行だけ
    _r3 = _f(np.zeros(4, np.float32))            # 形が変わったので記録し直す
    _after = dict(jaxort.STATS)

    _bytes = _f.export_onnx(np.zeros(2, np.float32))
    _model = onnx.load_from_string(_bytes)
    onnx.checker.check_model(_model)  # 手書きの protobuf が正しい ONNX であることの確認

    pd.DataFrame([
        {"項目": "ONNX のバイト数", "値": len(_bytes)},
        {"項目": "IR バージョン / opset", "値": f"{_model.ir_version} / {_model.opset_import[0].version}"},
        {"項目": "onnx.checker", "値": "OK"},
        {"項目": "3回呼んで増えた記録回数 (traces)", "値": _after["traces"] - _before["traces"]},
        {"項目": "3回呼んで増えた実行回数 (runs)", "値": _after["runs"] - _before["runs"]},
        {"項目": "結果", "値": f"{float(_r1):.4f}, {float(_r2):.4f}, {float(_r3):.4f}"},
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. 同じ関数での比較

    次の関数を、JAX 版（`jnp`, `jax.lax`）と jaxort 版（`onp`, `jaxort.lax`）で同じ形に書いて比べます。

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
def _(jax, jaxort, jnp, lax, np, onp):
    x_vec = np.linspace(-1, 1, 5, dtype=np.float32)
    x_mat = np.linspace(-1, 1, 12, dtype=np.float32).reshape(4, 3)
    key0 = np.asarray(jax.random.key_data(jax.random.PRNGKey(0)))

    def _sum_exp_j(x):
        return jnp.exp(x).sum()

    def _sum_exp_o(x):
        return onp.exp(x).sum()

    def _loop_j(x):
        return lax.fori_loop(0, 10, lambda i, s: s * 0.9 + jnp.sin(s), x)

    def _loop_o(x):
        return jaxort.lax.fori_loop(0, 10, lambda i, s: s * 0.9 + onp.sin(s), x)

    # 各ケース: (JAX 版, jaxort 版, 引数, jax2onnx の opset)
    # 乱数だけ opset 21 にする（opset 22 以降の RandomNormal は onnxruntime に実装がない）
    cases = {
        "exp/sum": (_sum_exp_j, _sum_exp_o, (x_vec,), None),
        "grad": (jax.grad(_sum_exp_j), jaxort.grad(_sum_exp_o), (x_vec,), None),
        "vmap": (jax.vmap(_sum_exp_j), jaxort.vmap(_sum_exp_o), (x_mat,), None),
        "ループ": (_loop_j, _loop_o, (x_vec,), None),
        "cond": (lambda x: lax.cond(x.sum() > 0, jnp.exp, lambda v: -v, x),
                 lambda x: jaxort.lax.cond(x.sum() > 0, onp.exp, lambda v: -v, x), (x_vec,), None),
        "ループの微分": (jax.grad(lambda x: _loop_j(x).sum()), jaxort.grad(lambda x: _loop_o(x).sum()), (x_vec,), None),
        "乱数": (lambda k: jax.random.normal(jax.random.wrap_key_data(k), (4,)),
                 lambda k: jaxort.random.normal(k, (4,)), (key0,), 21),
    }
    return (cases,)


@app.cell
def _(cases, collections, jax, jaxort, np, onnx, ort, to_onnx):
    def walk(graph, where="メイン"):
        """ONNX グラフのノードを、Loop や If の中（サブグラフ）まで含めて列挙する。"""
        for n in graph.node:
            yield where, n
            for a in n.attribute:
                subs = [a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs)
                for g in subs:
                    yield from walk(g, f"{where} › {n.op_type}.{a.name}")

    def run_onnx(model_bytes, args):
        sess = ort.InferenceSession(model_bytes)
        return sess.run(None, {i.name: a for i, a in zip(sess.get_inputs(), args)})[0]

    def compare(name):
        fj, fo, args, opset = cases[name]
        out = {"ref": np.asarray(jax.jit(fj)(*args))}
        # jax2onnx: 本物の JAX から ONNX を書き出し、onnxruntime で実行
        try:
            kw = {} if opset is None else {"opset": opset}
            m = to_onnx(fj, [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args], **kw)
            out["jax2onnx"] = {"model": m, "bytes": len(m.SerializeToString()),
                               "value": run_onnx(m.SerializeToString(), args), "error": None}
        except Exception as e:  # noqa: BLE001
            out["jax2onnx"] = {"model": None, "bytes": None, "value": None, "error": f"{type(e).__name__}: {e}"}
        # jaxort: その場で記録した ONNX を取り出し、バッチ軸 B=1 をつけて onnxruntime で実行
        try:
            b = jaxort.jit(fo).export_onnx(*args)
            out["jaxort"] = {"model": onnx.load_from_string(b), "bytes": len(b),
                             "value": run_onnx(b, [a[None] for a in args])[0], "error": None}
        except Exception as e:  # noqa: BLE001
            out["jaxort"] = {"model": None, "bytes": None, "value": None, "error": f"{type(e).__name__}: {e}"}
        return out

    results = {name: compare(name) for name in cases}

    def op_counts(model):
        return collections.Counter(n.op_type for _, n in walk(model.graph))

    return op_counts, results, walk


@app.cell
def _(mo, np, op_counts, pd, results):
    def _row(name, impl, r, ref):
        if r["error"]:
            return {"関数": name, "実装": impl, "ノード数": None, "演算の種類": "（書き出せない）",
                    "バイト数": None, "JAX との最大誤差": None, "備考": r["error"][:90]}
        c = op_counts(r["model"])
        err = float(np.max(np.abs(np.asarray(r["value"], np.float64) - ref)))
        return {"関数": name, "実装": impl, "ノード数": sum(c.values()),
                "演算の種類": ", ".join(f"{k}×{v}" if v > 1 else k for k, v in sorted(c.items(), key=lambda kv: -kv[1])),
                "バイト数": r["bytes"], "JAX との最大誤差": err, "備考": ""}

    summary = pd.DataFrame([
        _row(name, impl, res[impl], np.asarray(res["ref"], np.float64))
        for name, res in results.items() for impl in ("jax2onnx", "jaxort")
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
    def node_table(r):
        if r["error"]:
            return mo.callout(mo.md(f"書き出せませんでした。\n\n`{r['error'][:400]}`"), kind="danger")
        rows = [{"場所": where, "op": n.op_type, "入力": ", ".join(n.input), "出力": ", ".join(n.output)}
                for where, n in walk(r["model"].graph)]
        return mo.ui.table(pd.DataFrame(rows), selection=None, page_size=15)

    def value_text(v):
        return "—" if v is None else np.array2string(np.asarray(v), precision=6, suppress_small=True)

    _res = results[case_picker.value]
    mo.vstack([
        mo.md(f"**本物の JAX の結果**: `{value_text(_res['ref'])}`"),
        mo.hstack([
            mo.vstack([mo.md(f"**jax2onnx** の結果: `{value_text(_res['jax2onnx']['value'])}`"), node_table(_res["jax2onnx"])]),
            mo.vstack([mo.md(f"**jaxort** の結果: `{value_text(_res['jaxort']['value'])}`"), node_table(_res["jaxort"])]),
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
    n_samples = mo.ui.slider(50, 1000, step=50, value=300, label="サンプル数", show_value=True)
    mo.hstack([seed, n_samples], justify="start", gap=2)
    return n_samples, seed


@app.cell
def _(jax, jaxort, n_samples, np, ort, seed, to_onnx):
    _n = n_samples.value
    key = np.asarray(jax.random.key_data(jax.random.PRNGKey(seed.value)))
    _spec = [jax.ShapeDtypeStruct((2,), np.uint32)]

    normal_jax = np.asarray(jax.random.normal(jax.random.wrap_key_data(key), (_n,)))
    _m = to_onnx(lambda k: jax.random.normal(jax.random.wrap_key_data(k), (_n,)), _spec, opset=21)
    _sess = ort.InferenceSession(_m.SerializeToString())
    normal_j2o = _sess.run(None, {_sess.get_inputs()[0].name: key})[0]
    normal_ort = np.asarray(jaxort.jit(lambda k: jaxort.random.normal(k, (_n,)))(key))
    j2o_random_ops = sorted({n.op_type for n in _m.graph.node})
    return j2o_random_ops, normal_j2o, normal_jax, normal_ort


@app.cell
def _(alt, mo, normal_j2o, normal_jax, normal_ort, np, pd):
    _df = pd.concat([
        pd.DataFrame({"JAX の値": normal_jax, "その実装の値": normal_ort, "実装": "jaxort"}),
        pd.DataFrame({"JAX の値": normal_jax, "その実装の値": normal_j2o, "実装": "jax2onnx"}),
    ])
    _diag = alt.Chart(pd.DataFrame({"a": [-4, 4]})).mark_line(color="gray", strokeDash=[4, 4]).encode(
        x=alt.X("a:Q", title="JAX の値"), y=alt.Y("a:Q", title=None))

    def _panel(impl, color):
        pts = alt.Chart(_df[_df["実装"] == impl]).mark_circle(size=18, opacity=0.6, color=color).encode(
            x=alt.X("JAX の値:Q", scale=alt.Scale(domain=[-4, 4])),
            y=alt.Y("その実装の値:Q", scale=alt.Scale(domain=[-4, 4]), title=f"{impl} の値"),
            tooltip=["実装", "JAX の値", "その実装の値"],
        )
        return (_diag + pts).properties(width=260, height=260, title=impl)

    _chart = alt.hconcat(_panel("jaxort", "#4c78a8"), _panel("jax2onnx", "#f58518")).properties(
        title="同じ key で引いた正規乱数: JAX の値（横軸）と各実装の値（縦軸）")
    mo.vstack([
        _chart,
        mo.md(f"""
        - jaxort: 対角線の上に乗る（JAX との最大誤差 {np.max(np.abs(normal_ort - normal_jax)):.2e}）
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

    def _rotl(x, d):
        return lax.shift_left(x, jnp.uint32(d)) | lax.shift_right_logical(x, jnp.uint32(32 - d))

    def threefry(k0, k1, x0, x1):
        ks = [k0, k1, k0 ^ k1 ^ jnp.uint32(0x1BD11BDA)]
        x0 = x0 + ks[0]
        x1 = x1 + ks[1]
        for i in range(5):
            for r in _ROT[i % 2]:
                x0 = x0 + x1
                x1 = _rotl(x1, r)
                x1 = x0 ^ x1
            x0 = x0 + ks[(i + 1) % 3]
            x1 = x1 + ks[(i + 2) % 3] + jnp.uint32(i + 1)
        return x0, x1

    def _bits32(key, n):
        b0, b1 = threefry(key[0], key[1], np.zeros((n,), np.uint32), np.arange(n, dtype=np.uint32))
        return b0 ^ b1

    def _split2(key):
        b0, b1 = threefry(key[0], key[1], np.zeros((2,), np.uint32), np.arange(2, dtype=np.uint32))
        return jnp.stack([b0, b1], -1)

    def _fold_in(key, d):
        b0, b1 = threefry(key[0], key[1], np.zeros((1,), np.uint32), np.full((1,), d, np.uint32))
        return jnp.stack([b0[0], b1[0]])

    def _handmade(key):
        return _bits32(_fold_in(_split2(key)[1], 7), 8)

    def _reference(key):
        k = jax.random.wrap_key_data(key)
        return jax.random.bits(jax.random.fold_in(jax.random.split(k)[1], 7), (8,))

    _m = to_onnx(_handmade, [jax.ShapeDtypeStruct((2,), jnp.uint32)])
    _sess = ort.InferenceSession(_m.SerializeToString())
    _rows = []
    for _s in (0, 1, 42, 2**31 - 1):
        _k = np.asarray(jax.random.key_data(jax.random.PRNGKey(_s)))
        _a = _sess.run(None, {_sess.get_inputs()[0].name: _k})[0]
        _rows.append({"seed": _s, "ONNX (手書き threefry)": str(_a[:3]) + " …",
                      "jax.random.bits": str(np.asarray(_reference(_k))[:3]) + " …",
                      "8個すべて一致": bool(np.array_equal(_a, np.asarray(_reference(_k))))})
    pd.DataFrame(_rows)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. まとめ

    | | jax2onnx 0.19.1 | jaxort 0.3.0 |
    |---|---|---|
    | 何をするか | JAX → ONNX ファイルの変換 | JAX の代役として記録と実行を両方する |
    | JAX 本体 | 必要 | 不要（ブラウザで動く） |
    | 定数の扱い | jaxpr の定数がそのまま入る | 引数に依存しない値は NumPy で先に計算（`CArr`） |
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
