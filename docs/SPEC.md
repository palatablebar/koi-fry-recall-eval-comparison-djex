# koi_fry_recall 契约与数学规格说明

## 1. 输入规范化契约 (`fry_query_intake`)

| 字段 | 输入形式 | 规范化结果 | 物理边界与校验 |
|---|---|---|---|
| `query` | UTF-8 字符串（可含 BOM、零宽 `Cf`、全角字符） | NFKC 规范化并折叠空白 | 清洗后非空，否则抛出 `EMPTY_QUERY` |
| `length_spec` | `"12-15cm"` / `"130-170mm"` / `"20cm"` | `(min_length_cm, max_length_cm)` | `0 < min <= max <= 120.0` |
| `dest_temp_spec` | `"26.5℃"` / `"88F"` / `"24C"` | `dest_temp_c`（摄氏度） | `-30.0 <= dest_temp_c <= 60.0` |
| `oxygen_spec` | `"28h"` / `"24小时"` / `"1800m"` | `oxygen_tolerance_hours`（小时） | `1.0 <= hours <= 72.0` |
| `domain_signal_ratio` | 匹配锦鲤品系/血统/养殖词元的词元占比 | `[0.0, 1.0]` 浮点数 | 用于下游自由能联合 OOD 拒识 |

## 2. 三路召回与尺度不变融合 (`pond_multi_recall`)

1. **三路打分**：
   - `bloodline_inverted`：品系/血统精确匹配、标签命中与体长区间交并比加权（自然量纲 `0..35`）。
   - `pattern_vector`：8 维体型花色特征向量余弦相似度（自然量纲 `[-1, 1]`）。
   - `pond_fulfillment`：活体到达率、养殖场信誉与月发运箱量对数加权（自然量纲 `0..1000`）。
2. **Welford Z-Score 标准化**：
   $$z_i = \mathrm{clip}\!\left(\frac{x_i - \mu}{\sigma}, -6, 6\right), \quad \sigma > 10^{-12}$$
   当单路分数整体乘以任意正常数 $c > 0$ 时，$z_i$ 与通道内排名 $\mathrm{rank}_c(d)$ 均保持严格不变。
3. **Reciprocal Rank Fusion (RRF)**：
   $$\mathrm{RRF}(d) = (k_{\mathrm{rrf}} + 1)\sum_{c} \frac{\tilde{w}_c}{k_{\mathrm{rrf}} + \mathrm{rank}_c(d)}$$

## 3. 规则优先级仲裁 (`gill_quarantine_gate`)

仲裁优先级严格全序：
$$\texttt{QUARANTINE\_BAN} (400) > \texttt{HEATWAVE\_OXYGEN\_STOP} (300) > \texttt{AIRPORT\_CURFEW} (200) > \texttt{GRADE\_PREF} (100)$$
同层级按 `(-sub_priority, -action_severity, rule_id)` 确定性排序；任意输入排列均映射至唯一规范顺序。

## 4. IPS 纠偏、平移 Softmax 与 OOD 门限 (`koi_ips_calibrator`)

- **截断逆倾向权重**：
  $$p(\mathrm{pos}) = \max\left(p_{\min}, \frac{1}{(\mathrm{pos}+1)^{\eta}}\right), \quad w_{\mathrm{IPS}} = \min\!\left(w_{\mathrm{cap}}, \frac{1}{p(\mathrm{pos})}\right)$$
  $$\tilde{z}_i = z_i + \alpha \cdot \ln(w_{\mathrm{IPS}}) \cdot q_i$$
- **平移 LogSumExp 与温度缩放 Softmax**：
  $$m = \max_j \frac{\tilde{z}_j}{T}, \quad \mathrm{LSE} = m + \ln\sum_j \exp\!\left(\frac{\tilde{z}_j}{T} - m\right), \quad P_i = \exp\!\left(\frac{\tilde{z}_i}{T} - \mathrm{LSE}\right)$$
  在 `±500` 量级 logits 下相对 60 位 `Decimal` 参考实现绝对误差 `< 1e-6`。
- **Helmholtz 自由能 OOD 拒识**：
  $$E = -T \cdot \mathrm{LSE}$$
  当 `domain_signal_ratio < min_domain_signal` 或 `E > max_free_energy` 时返回 `OOD_REJECTED`。

## 5. 最大余额纯氧配箱守恒 (`ox_bag_quota_mixer`)

令可配总额 $B = \min(B_{\mathrm{req}}, \sum_i \mathrm{cap}_i)$，按权重份额计算 `Decimal` 精确配额 $q_i = B \cdot \tilde{w}_i$，取整 $a_i = \lfloor q_i \rfloor$ 后按余数 $r_i = q_i - a_i$ 降序逐一补齐差额（受 $\mathrm{cap}_i$ 约束时迭代再分配），严格满足：
$$\sum_{i} a_i = B$$

## 6. 持久化、哈希链与离线评测 (`koi_ban_hub` / `koi_dispatch_log` / `fry_recall_eval`)

- **WAL 乐观锁**：`BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version`，不匹配立即回滚并拒绝提交。
- **哈希链公式**：`entry_hash = SHA256(canonical_json({voucher_id, request_id, config_hash, decision, reason_codes, payload_hash, prev_hash}))`。
- **离线评测分桶**：`EVALUATED_POSITIVE`、`EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS`、`ALL_NEGATIVE_BUCKET`；`EMPTY_RELEVANT_SET` 不进入正例分母而单独报告弃权正确率，杜绝除零异常。
