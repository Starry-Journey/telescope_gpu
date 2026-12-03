<!--
PR 规范（WP8）：对外文档中英双版同步更新——改中文必须同 PR 改英文，
术语以 docs/术语表.md 为准。以下四个小节均为必填。
-->

对外文档中英双版同步更新（见 [docs/术语表.md](docs/术语表.md)）。

## 中文摘要

<!-- 本 PR 做了什么、为什么；涉及行为/口径变化时明确写出。 -->

## English summary

<!-- What this PR does and why; state any behaviour/specification change explicitly. -->

## 测试结果 / Test results

<!-- 勾选实际执行的项，并附数字（通过/失败/skip 数）。 -->

- [ ] products（基线 144 通过 + 2 skip）
- [ ] desktop（基线 19）
- [ ] pipeline（基线 8）
- [ ] ml（基线 7）
- [ ] ctest linux-cpu（基线 13）/ linux-cuda（基线 3）/ framework（基线 14）
- [ ] `scripts/check_doc_links.py` → doc links OK
- [ ] GUI 相关 PR：附自动截图（offscreen 导出 + sidecar）

## 数值锚点对照 / Numerical anchors

<!-- 触碰数值路径时必填；未触碰可写"无 / none"并说明理由。标签体系见 docs/术语表.md。 -->

| 锚点 | 旧值 | 新值 | 说明 |
|---|---|---|---|
|  |  |  |  |
