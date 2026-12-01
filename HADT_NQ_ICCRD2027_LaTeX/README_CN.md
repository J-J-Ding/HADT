# ICCRD 2027 论文源文件

正文入口为 `main.tex`，按组委会提供的 `sample-sigconf.tex` 使用
`\documentclass[sigconf]{acmart}` 正式双栏排版，已移除匿名、review 选项。
模板要求修改后的文件使用不同名称，因此成稿沿用 `main.tex`。
正文、图表、实验数值及参考文献沿用现有稿件；共同历史修正的文字已明确为直接历史到未来支路。

## 文件

- `main.tex` / `main.pdf`：完整正文与编译结果；会议元数据、全部章节、表格及分析均写在这一个 TeX 文件中。
- `figures/`：实际引用的图片。
- `references.bib`：参考文献。
- `supplement.tex` / `supplement.pdf`：独立单文件补充材料，包含完整消融、区间和点预测等结果。
- `acmart.cls`、`ACM-Reference-Format.bst`：项目已有模板依赖。
- `build.sh`、`compile_windows.bat`：编译入口。

组委会本次提供的是 `.tex` 示例文件，没有提供新版 `.cls` / `.bst`；
当前保留项目已有的 acmart v1.71，不把示例文件的更新等同于文档类升级。

## 编译

Linux/macOS，在本目录运行：

```bash
bash build.sh
```

本仓库优先使用 `.tools/tectonic/tectonic`，也可使用 PATH 中的 Tectonic，
或回退到安装了 acmart 依赖的 pdflatex/BibTeX。
已有缓存时可设置 `TECTONIC_OFFLINE=1`。脚本编译正文及补充材料，
将 PDF 放回本目录，辅助文件使用临时目录。
Windows 安装 TeX Live 或 MiKTeX 后，运行 `compile_windows.bat` 编译正文。

## 提交前待填

`main.tex` 和 `supplement.tex` 已填写 Junjie Ding、Jiang-Wen Xiao、Yan-Wu Wang、Xiao-Kang Liu，
共同单位为华中科技大学人工智能与自动化学院；PDF 作者栏暂不单独标注通讯作者。
四位作者邮箱及单位完整地址已按提供信息录入。
两个 TeX 文件开头的会议日期和地点沿用原稿，待组委会确认；
版权归属、DOI、ISBN、价格及投稿编号按正式通知或版权表补齐。
目前没有使用示例作者、示例 DOI 或示例 ISBN；`setcopyright{none}` 仅为待填状态。
完成这些字段后应重新编译，作者数量会影响分页。模板本身没有给出会议页数限制，未自行删减实验内容。

## 清理与归档

迁移前完整文件和原始新模板备份在项目根目录：
`outputs/paper_template_archive/20261201_115333/before/`。
同级 `migration.json` 记录保留及移出文件。
重复模板、旧版图件、未引用结果、审计统计、旧源码 ZIP 和编译缓存已移出本投稿目录。
训练记录、数据与模型代码未作修改。

正文和补充材料分别为单文件，不再使用 `\input` 拆分章节和表格。
参考文献仍由 `references.bib` 管理，图片保留在 `figures/`。
合并前版本已备份至项目根目录 `outputs/paper_template_archive/single_file_20261201_115646/before/`。

## 七分位数预测图

`figures/combined_dataset_forecasts.pdf` 使用三层灰色区间表示 50%、80%、90%
中心区间，橙线表示中位数，并绘出其余六个分位数边界；预测值和样例选择不变。
绘图命令：`python scripts/draw_combined_forecasts.py`（在项目根目录运行）。
缓存原始数组及来源记录位于 `outputs/paper_plot_data/combined_forecasts/`，
可通过 `--data-dir` 指定其他缓存目录。

## 正文框架图

最终框架图为 `figures/hda_nq_architecture.pdf`，由用户提供的
`HDA-NQ_editable_architecture.pdf` 原样重命名。正文已引用该 PDF；
旧框架图已移出投稿目录，归档至项目根目录 `outputs/architecture_replacement/20261201_171912`。
