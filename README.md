> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# koi_fry_recall — 观赏锦鲤鱼苗多路召回融合与充氧检疫禁运联动服务

纯 Python 3.11 标准库零第三方依赖后端系统，面向观赏锦鲤批发商提供多路异构鱼池召回、鳃病检疫与高温断氧仲裁、IPS 曝光位置去偏校准、最大余额纯氧打包配额分配、SQLite WAL 禁运规则版本管理及 SHA-256 放行凭证台账。

## 目录结构

- `src/koi_fry_recall/fry_query_intake/`：批发检索规范化（NFKC、零宽字符剥离、体长/温区/纯氧时长单位归一）
- `src/koi_fry_recall/pond_multi_recall/`：并行三路异构召回（血统倒排、体态向量余弦、履约热销）与 Z-Score / RRF 尺度不变融合
- `src/koi_fry_recall/gill_quarantine_gate/`：鳃病检疫、高温断氧、航运宵禁与品系偏好优先级仲裁网关
- `src/koi_fry_recall/koi_ips_calibrator/`：IPS 曝光纠偏、极值平移 LogSumExp/Softmax 校准与自由能 OOD 拒识
- `src/koi_fry_recall/ox_bag_quota_mixer/`：最大余额法（Hamilton）纯氧装箱配额守恒分配
- `src/koi_fry_recall/koi_ban_hub/`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁的禁运规则发布/回滚与下游缓存广播
- `src/koi_fry_recall/koi_dispatch_log/`：SHA-256 哈希链禁运拦截/放行凭证台账与 `fsync + os.replace` 原子导出
- `src/koi_fry_recall/fry_recall_eval/`：Recall@k、MRR、NDCG@k 离线评测与空相关集/全负样本分桶防护
- `src/koi_fry_recall/paired_recall_eval/`：新旧排序成对指标报告（暂定/终版发布、标注指纹失效、SQLite 断点续评）

## 快速运行

### 1. 运行完整单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 子命令

```bash
# 端到端样本流程演示
PYTHONPATH=src python3 -m koi_fry_recall.cli demo

# 脏数据与边界场景验证（陈旧版本冲突、OOD 噪声、±500 logits、空集评测）
PYTHONPATH=src python3 -m koi_fry_recall.cli degraded

# 单条检索请求
PYTHONPATH=src python3 -m koi_fry_recall.cli recall --query "红白 锦鲤 12-15cm" --dest-temp 26C --boxes 8

# 禁运版本查看
PYTHONPATH=src python3 -m koi_fry_recall.cli policy --action state

# 召回评测指标
PYTHONPATH=src python3 -m koi_fry_recall.cli eval

# 新旧排序成对评测（AUTO：标注未齐先发 PROVISIONAL，补齐后再发 FINAL）
PYTHONPATH=src python3 -m koi_fry_recall.cli eval-paired
# 模拟评测中断：本次最多新计分 2 条，进度落盘
PYTHONPATH=src python3 -m koi_fry_recall.cli eval-paired --interrupt-after 2
# 再次执行即从检查点恢复；--report-id 查历史（含已 SUPERSEDED）报告，--list 列出全部报告
PYTHONPATH=src python3 -m koi_fry_recall.cli eval-paired --list
```

### 3. 启动 HTTP JSON API（容器端口 `8000`，宿主机映射 `19609`）

```bash
PYTHONPATH=src python3 -m koi_fry_recall.server --host 0.0.0.0 --port 19609
```

或通过 Docker Compose 启动：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19609/healthz
```

## HTTP API 路由

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/healthz` | 服务健康与当前生效 `config_hash` |
| `GET` | `/routes` | 接口路由清单 |
| `POST` | `/api/koi/recall` | 完整多路召回、检疫仲裁、IPS 校准与纯氧配箱 |
| `POST` | `/api/koi/gate` | 独立检疫、高温与宵禁规则冲突仲裁 |
| `POST` | `/api/koi/quota` | 独立最大余额纯氧装箱配额计算 |
| `GET` | `/api/ban/state` | 查询当前禁运规则版本、历史与缓存失效记录 |
| `POST` | `/api/ban/publish` | 乐观锁发布新禁运规则版本并广播失效下游缓存 |
| `POST` | `/api/ban/rollback` | 乐观锁回滚至历史禁运版本 |
| `POST` | `/api/eval/recall` | 离线计算 Recall@k、MRR 与 NDCG@k |
| `POST` | `/api/eval/paired` | 新旧排序成对评测，发布暂定/终版报告并支持断点续评（待补标注时 FINAL 返回 409） |
| `GET` | `/api/eval/paired/reports` | 列出全部成对报告（含已失效的历史报告） |
| `GET` | `/api/eval/paired/reports/{report_id}` | 查询单份成对报告，失效报告内容仍可查 |
| `GET` | `/api/dispatch/chain` | 校验并查询 SHA-256 凭证哈希链（可选 `?export=1` 原子导出） |
