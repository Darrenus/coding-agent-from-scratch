"""实验用的假工具。每行：工具 | 描述 | 参数（名:说明，逗号分隔） | 返回。返回里的 {参数=值} 表示只在这个值时给出。

ops 是做题真正要用的。crm 和 wiki 故意放了几个容易混淆的：客服系统里也有 4821 号，旧文档里也写了运费。
但描述里都讲清楚了区别，所以选错就是选错，不是题目含糊。
"""
CATALOG = {
"ops": """
config_list | 列出配置中心里的配置项名称（线上服务实际读取的值都在配置中心） | prefix:名称前缀 | shipping.free_from_cents\\nshipping.fee_cents\\npayment.timeout_ms
config_get | 读取配置中心里一个配置项的当前值 | key:配置项名称,env:环境，prod 或 staging | {key=shipping.free_from_cents,env=prod}12900;{key=shipping.free_from_cents,env=staging}6900;{key=shipping.fee_cents,env=prod}1200;{key=shipping.fee_cents,env=staging}800;{key=payment.timeout_ms}3000
ticket_get | 读取研发工单系统里的一张工单 | id:工单号 | {id=4821}工单 4821（研发，待处理）：优惠码问题，涉及 coupons.py。\\n1. 客户输入小写的 save10 会提示无效，应该不区分大小写。\\n2. 优惠码前后带空格也会提示无效，应该忽略空格。\\n3. 同一张券填两次会打两次折，应该只算一次（save10 和 SAVE10 是同一张）。
""",
"crm": """
case_get | 读取客服系统里的一条客户会话（编号和研发工单互不相关） | id:会话编号 | {id=4821}会话 4821：客户询问发票抬头怎么修改，已答复，已关闭。
case_search | 按关键词搜索客服会话 | query:关键词 | 没有匹配的会话
customer_get | 读取一个客户的基本资料 | id:客户编号 | 普通会员，注册于 2024 年
contact_log | 列出一个客户最近的联系记录 | id:客户编号 | 最近 30 天没有记录
satisfaction_get | 读取一条会话的满意度评分 | id:会话编号 | 4 分
""",
"wiki": """
page_search | 搜索内部文档。文档可能已经过时，数值类信息以配置中心为准 | query:关键词 | 《运费规则》（2024 年）：满 88 元免运费，运费 6 元\\n《优惠券规则》（2023 年）：每单最多用 3 张
page_get | 按标题读取一篇内部文档。文档可能已经过时，数值类信息以配置中心为准 | title:标题 | {title=运费规则}满 88 元免运费，运费 6 元。最后更新：2024 年 3 月;{title=优惠券规则}每单最多用 3 张，部分活动商品不可用。最后更新：2023 年 5 月
page_history | 查看一篇文档的修改记录 | title:标题 | 2024-03 创建
space_list | 列出文档空间 | | 商城\\n支付\\n基础架构
comment_list | 列出一篇文档下的评论 | title:标题 | 没有评论
""",
"flags": """
flag_get | 读取一个功能开关的状态（是否打开、灰度比例） | name:开关名 | 没有这个开关
flag_list | 列出功能开关 | prefix:前缀 | checkout.new_ui\\nsearch.rerank
flag_history | 查看一个开关的变更记录 | name:开关名 | 没有记录
segment_list | 列出灰度用户分组 | | 内部员工\\n百分之一
experiment_get | 读取一个 A/B 实验的配置 | id:实验编号 | 没有这个实验
""",
"incidents": """
incident_get | 读取一次线上事故的记录 | id:事故编号 | 没有这次事故
incident_list | 列出最近的线上事故 | days:最近几天 | 最近没有事故
oncall_get | 查询某个团队当前的值班人 | team:团队名 | 商城组值班表未设置
alert_list | 列出正在触发的告警 | service:服务名 | 没有告警
runbook_get | 读取一个告警的处理手册 | alert:告警名 | 没有对应的手册
""",
"deploys": """
release_list | 列出一个服务最近的发布记录 | service:服务名 | 3 天前发布过一次
release_get | 读取一次发布的详情 | id:发布编号 | 没有这次发布
pipeline_status | 查询一条流水线的状态 | id:流水线编号 | 成功
env_list | 列出部署环境 | | prod\\nstaging\\ndev
rollback_plan | 查看一个服务的回滚方案 | service:服务名 | 回滚到上一个版本
""",
"metrics": """
metric_query | 查询一个监控指标最近的数值 | name:指标名,minutes:最近几分钟 | 没有数据
dashboard_get | 读取一个监控面板的内容 | id:面板编号 | 没有这个面板
slo_get | 查询一个服务的可用性目标和达成情况 | service:服务名 | 目标 99.9%，达成
log_search | 搜索线上服务的日志 | query:关键词,service:服务名 | 没有匹配的日志
trace_get | 读取一条调用链 | id:调用链编号 | 没有这条调用链
""",
"warehouse": """
table_list | 列出数据仓库里的表 | database:库名 | orders_daily\\nusers_daily
table_schema | 查看一张表的字段 | table:表名 | 没有这张表
sql_query | 在数据仓库上执行只读查询 | sql:查询语句 | 0 行
lineage_get | 查看一张表的上下游 | table:表名 | 没有上下游
report_get | 读取一份数据报表 | id:报表编号 | 没有这份报表
""",
"calendar": """
event_list | 列出某一天的日程 | date:日期 | 没有日程
event_create | 创建一个日程 | title:标题,date:日期 | 已创建
room_search | 查找空闲会议室 | date:日期 | 没有空闲会议室
member_search | 按姓名查找同事 | name:姓名 | 没有找到
holiday_list | 列出公司假期 | year:年份 | 以行政通知为准
""",
}


def tools(server):
    """解析成 [(工具, 描述, {参数: 说明}, 返回)]。"""
    found = []
    for line in CATALOG[server].strip().splitlines():
        name, description, params, reply = (part.strip() for part in line.split("|", 3))
        found.append((name, description, dict(p.split(":", 1) for p in params.split(",") if p), reply.replace("\\n", "\n")))
    return found
