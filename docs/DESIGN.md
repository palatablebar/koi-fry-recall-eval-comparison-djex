# 观赏锦鲤鱼苗多路召回融合与充氧检疫禁运联动 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向观赏锦鲤批发与航空冷链活体发运场景，联合完成多路异构召回融合、生物检疫与高温断氧仲裁、曝光位置去偏校准、纯氧箱配额守恒分配、SQLite WAL 规则乐观锁发版及 SHA-256 放行凭证留痕。
- 目标场景：锦鲤批发商在线检索指定品系（红白、大正三色、昭和、白写等）与体长规格鱼苗，系统在高温天气、机场货运宵禁与鳃病检疫动态变化下给出可空运鱼池配箱清单与不可篡改拦截凭证。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `fry_query_intake` | NFKC 与零宽字符清洗、品系别名归一、体长/温度/纯氧耐受单位换算 | `CLI recall` / `POST /api/koi/recall` | `src/koi_fry_recall/fry_query_intake/service.py` | `tests/test_fry_query_intake.py` |
| `pond_multi_recall` | 血统倒排、体态向量余弦、养殖场履约热销三路并行召回与 Z-Score/RRF 融合 | `POST /api/koi/recall` | `src/koi_fry_recall/pond_multi_recall/service.py` | `tests/test_pond_multi_recall.py` |
| `gill_quarantine_gate` | 鳃病禁运、高温断氧、航运宵禁与品系偏好优先级仲裁及 `config_hash` 缓存 | `POST /api/koi/gate` | `src/koi_fry_recall/gill_quarantine_gate/service.py` | `tests/test_gill_quarantine_gate.py` |
| `koi_ips_calibrator` | 逆倾向加权（IPS）位置纠偏、平移 LogSumExp/Softmax 与自由能 OOD 拒识 | `POST /api/koi/recall` | `src/koi_fry_recall/koi_ips_calibrator/service.py` | `tests/test_koi_ips_calibrator.py` |
| `ox_bag_quota_mixer` | 最大余额法纯氧装箱配额守恒分配与高温减密冰袋配比 | `POST /api/koi/quota` | `src/koi_fry_recall/ox_bag_quota_mixer/service.py` | `tests/test_ox_bag_quota_mixer.py` |
| `koi_ban_hub` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁发版/回滚与下游缓存失效广播 | `CLI policy` / `POST /api/ban/publish` / `POST /api/ban/rollback` | `src/koi_fry_recall/koi_ban_hub/service.py` | `tests/test_koi_ban_hub.py` |
| `koi_dispatch_log` | SHA-256 哈希链拦截/放行凭证台账与 `fsync + os.replace` 原子导出 | `GET /api/dispatch/chain` | `src/koi_fry_recall/koi_dispatch_log/service.py` | `tests/test_koi_dispatch_log.py` |
| `fry_recall_eval` | Recall@k、MRR、NDCG@k 计算与空相关集/全负样本显式分桶 | `CLI eval` / `POST /api/eval/recall` | `src/koi_fry_recall/fry_recall_eval/service.py` | `tests/test_fry_recall_eval.py` |
| `paired_recall_eval` | 新旧排序成对指标（均值差、胜/平/负计数）、暂定/终版发布决策、标注指纹失效与断点续评 | `CLI eval-paired` / `POST /api/eval/paired` / `GET /api/eval/paired/reports` | `src/koi_fry_recall/paired_recall_eval/service.py` | `tests/test_paired_recall_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 单路召回分值尺度相差百倍 | 某路原始分放大导致其它两路被淹没 | 通道内独立 Welford Z-Score 标准化与秩次倒数融合（RRF），对正数倍缩放保持严格排序不变 | `src/koi_fry_recall/pond_multi_recall/service.py` | `tests/test_pond_multi_recall.py::TestPondMultiRecall::test_scaling_single_channel_by_100x_preserves_rrf_zscore_and_hybrid_order` |
| 多级检疫/高温/偏好规则同时命中 | 规则数组书写顺序改变仲裁结果 | 载入即按 `(-tier_rank, -sub_priority, -action_severity, rule_id)` 排序，强制 `QUARANTINE_BAN > HEATWAVE_OXYGEN_STOP > AIRPORT_CURFEW > GRADE_PREF` | `src/koi_fry_recall/gill_quarantine_gate/service.py` | `tests/test_gill_quarantine_gate.py::TestGillQuarantineGate::test_arbitration_is_invariant_to_arbitrary_rule_list_permutations` |
| 极端校准 Logits 达到 `±500` | `exp(x)` 溢出 `Inf` 或下溢全零 | 减去局部最大值 `max(z)` 计算平移 LogSumExp 与温度缩放 Softmax，与 60 位 `Decimal` 基线误差 `<1e-6` | `src/koi_fry_recall/koi_ips_calibrator/service.py` | `tests/test_koi_ips_calibrator.py::TestKoiIpsCalibrator::test_extreme_positive_500_logits_stable_and_match_decimal_reference` |
| 域外噪声查询与头部曝光偏置 | 非水产查询强行放行；尾部高质鱼池被头部池埋没 | 结合 Helmholtz 自由能阈值与领域词元比例触发 OOD 拒识；采用截断 IPS 权重提升低曝光高履约鱼池排序 | `src/koi_fry_recall/koi_ips_calibrator/service.py` | `tests/test_koi_ips_calibrator.py::TestKoiIpsCalibrator::test_ips_debiasing_elevates_underexposed_high_quality_tail_lot` |
| 多品系纯氧装箱整数舍入漂移 | 各自四舍五入后总箱数多一箱或少一箱 | 采用 `Decimal` 最大余额法并支持库存上限迭代再分配，保证分配总和精确守恒等于可配箱数 | `src/koi_fry_recall/ox_bag_quota_mixer/service.py` | `tests/test_ox_bag_quota_mixer.py::TestOxBagQuotaMixer::test_largest_remainder_exact_conservation_for_equal_three_way_split` |
| 禁运规则并发发版与缓存陈旧 | 陈旧版本覆盖新规，下游沿用旧版决策缓存 | `KoiWalVault` 在 `BEGIN IMMEDIATE` 内校验 `expected_version == active_version`；提交后向三模块广播 `config_hash` 失效 | `src/koi_fry_recall/koi_wal_vault.py` / `src/koi_fry_recall/koi_ban_hub/service.py` | `tests/test_koi_ban_hub.py::TestKoiBanHub::test_publish_broadcasts_config_hash_invalidation_to_three_downstream_modules` |
| 离线评测含空相关集与全负预测 | 除零崩溃或易查询掩盖召回坍塌 | 显式划分 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS`、`ALL_NEGATIVE_BUCKET` 与 `EVALUATED_POSITIVE` 四类分桶 | `src/koi_fry_recall/fry_recall_eval/service.py` | `tests/test_fry_recall_eval.py::TestFryRecallEval::test_empty_relevant_set_is_bucketed_and_excluded_from_positive_denominator` |
| 新旧排序对照缺少单侧预测、空预测与迟到标注 | 缺失预测污染成对分母；空预测被误剔除；暂定/终版发布时机失控 | 任一侧预测缺失即剔除成对分母并显式分桶，空数组仍按零分计入；`AUTO/PROVISIONAL/FINAL` 模式配合 `pending_query_ids` 决策，待补标注时 FINAL 返回 409 | `src/koi_fry_recall/paired_recall_eval/service.py` | `tests/test_paired_recall_eval.py::TestPairedRecallEval::test_empty_predictions_still_score_zero_but_missing_side_is_excluded` |
| 标注修订后旧报告失真、评测中断后重复计分 | 运营读到过期结论；恢复运行把同一查询二次计入 | 标注指纹变化即把旧报告置 `SUPERSEDED`（快照永久可查）并发布反映新标注的报告；每条输入出现按复合主键即时落检查点，恢复只处理未保存出现 | `src/koi_fry_recall/paired_recall_eval/store.py` | `tests/test_paired_recall_eval.py::TestPairedRecallEval::test_interrupted_run_resumes_and_never_scores_same_query_twice` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：禁运规则版本号严格单调递增，回滚通过生成新版本实现而不覆盖历史记录；每次生效 `config_hash` 变更均同步失效 `gill_quarantine_gate`、`koi_ips_calibrator` 与 `koi_dispatch_log` 三个下游缓存。
- **箱数守恒与防篡改重放**：装箱分配总和恒等于 `min(requested_boxes, sum(available_boxes))`；凭证台账自全零创世哈希起以 SHA-256 逐条串联，`verify_chain()` 可定位任意篡改或断链序号。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖外部网络权重、向量数据库或第三方服务。
- 非法请求统一返回 HTTP 400 JSON 错误；乐观锁版本冲突返回 HTTP 409 JSON 冲突说明。
