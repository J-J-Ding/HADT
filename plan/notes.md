
- 结论精简沿用正文中的 25/28 和 7/7 结果，保留分位数有序与经验覆盖率的区别；本次不执行整篇六页压缩。

- 2026-12-01: 未来方向限于区间校准和变量间依赖；结论主体为方法与实验结果。

- 2026-12-01: 仅修改表一，HDA-NQ置首；同年不区分月份。对照为TimeMixer、iTransformer、PatchTST、DLinear。

- 2026-12-01: 按最新要求删除表一模型年份，保留新到旧列顺序；已重新编译并核对表头。

- 2026-12-01: 将正文三张表共36个加粗数字单元格统一为数学模式的mathbf，字号和数值不变；已重新编译。

- 表格字体最终修正：数字统一使用ACM文字字体，最优值textbf，非最优值常规字重；数学模式仅保留运算符。此前mathbf/boldsymbol在当前模板编译链中未正常显示加粗，已替换。

- 2026-12-01: 3.1标题改为Historical Feature Extraction，正文未改；重新编译并验证PDF标题。提供本节中文翻译供用户核对。

- 2026-12-01: Method开头定义历史窗口、预测长度、七分位数输出和50/80/90%中心区间；只改开头段，未改后续方法、实验、摘要。

- 2026-12-01: Method开头明确long-term multivariate probabilistic forecasting任务，按用户要求删除区间覆盖率和中位数点预测说明；已重新编译并核对。

- 2026-12-01: 将Method开头的七分位数集合改为无编号独立公式，避免行内溢出；重新编译并检查。

- 2026-12-01: 按用户要求将3.1的RevIN缩为一句并保留引用，删去独立公式和实现解释；均值和标准差符号移到3.3逆归一化公式处简要定义。已编译验证。

- 2026-12-02: 用户强调方法表述以设计思路、模块作用和信息流为主，避免说明书式张量/层宽清单。参考WFTNET.pdf的框架叙述；数值配置集中放实验设置，保留复现信息。

- 2026-12-02: 按用户要求删除3.4独立标题和pinball公式，在第三章末尾保留一句端到端均值pinball训练说明；其余内容不变，编译并核对PDF通过。

- 2026-12-02: 按用户要求将4.1精简为数据集、baseline和训练显卡说明；GPU经nvidia-smi确认为RTX5090（32GB）。删除超参数和初始化清单、区间得分公式；结果段保留一句NIS归一化及汇总定义。表格数值和图件未变，重新编译通过。

- 2026-12-02: 主对比结果前三段合并为一段，保留25/28最优、Traffic/Weather提升范围和Electricity两设置提升；删去逐模型胜出计数和逐例差距复述。其他内容不变，已编译核对。

- 2026-12-02: 按用户明确给出的三句内容保留表2指标定义、汇总方式、七数据集最优结论，删除后续覆盖率数值与分析。已重新编译核对。

- 2026-12-02: 按用户提供的简短文字替换预测示例图正文说明，保留50/80/90%区间及橙色中位数解释；图件和数值未改，重新编译通过。

- 2026-12-02: 按用户提供的三段文字调整消融说明：保留变体定义、H96损失及交叉率、事件MAE定义与最低误差结论；删去H720分析和多余归因。表格图件不变，重新编译核对通过。

- 2026-12-02: 用户要求两项补实验覆盖全部4个预测长度，正文聚焦改善结果。完整保留252项全部指标，按三种子均值生成改善候选；不按单次种子筛选，不测试集调参。正式训练等待空闲GPU；当前论文仅包含已有完成的ETTh1结果。

- 2026-12-02: 按用户要求将图2各子图标题简化为数据集名称，去掉特征名、H和示例R²；原始缓存数组哈希不变，已重绘PDF/PNG/SVG并重新编译论文。

- 2026-12-02: 用户进一步授权显存足够时每张卡同时运行多个程序。采用主队列+独立辅助调度，每GPU最多2个本研究worker，保留训练12GiB/仅评估6GiB可用显存门槛，不改batch或训练预算，不中断当前4个评估任务。训练由用户systemd服务管理，不依赖聊天/网络连接；论文编译默认使用已有离线缓存，Git推送失败后服务自动重试。

2026-12-03: Reduced repeated background and result narration in Introduction/4.3/4.5 only. Preserved existing captions, float declarations, data, model equations and references.bib. Verified citation-set equality against pre-edit source (20 keys); full main PDF now six pages including references. Style check found no banned phrases; TeX environments manually reviewed. Build: .tools/tectonic/tectonic --only-cached --bundle https://relay.fullyjustified.net/default_bundle_v33.tar --outdir /tmp/hda-compression-build HADT_NQ_ICCRD2027_LaTeX/main.tex.

2026-12-03: At user request, restored Introduction verbatim from 2cf5633; retained compressed Sections 4.3 and 4.5 and all citations. Recompiled main.pdf successfully; current manuscript is seven pages including references.
