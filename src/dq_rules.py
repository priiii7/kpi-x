"""
Data-quality contract and rule set.

CONTRACT   expected columns + type families for every raw source, with known aliases so a renamed column is MAPPED and LOGGED (not silently NULL).
RULES      declarative: each rule says which table/dimension it belongs to, how severe it is, what the pipeline DOES about it, and (for evaluation)
           which injected defect class it is supposed to detect.
Actions    quarantine        row removed from the warehouse, key + reason kept in dq.quarantine
           repair_null       bad value replaced by NULL (never by an invented number); logged in dq.repair_log
           repair_reference  value restored from a reference table by a deterministic business rule; logged
           dedupe            duplicate primary key: keep the copy that passes validation, count the rest as removed
           flag              reported and scored, data kept (e.g. legitimately missing device)
"""
from dataclasses import dataclass

TYPE_FAMILY = {"INTEGER": "int", "BIGINT": "int", "SMALLINT": "int", "TINYINT": "int", "HUGEINT": "int", "DOUBLE": "float", "FLOAT": "float", "DECIMAL": "float", "DATE": "date", "TIMESTAMP": "timestamp",
               "VARCHAR": "string", "BOOLEAN": "bool", "NULL": "any"}
# logical table -> (primary key, expected columns -> type family, aliases {expected: [alternatives]}, source files)
CONTRACT = {
    "customers": dict(pk=["customer_id"], files=["customers"], cols=dict(customer_id="int", signup_date="date", signup_ts="timestamp", region_id="int", segment="string", acquisition_channel="string", acquisition_campaign_id="int", primary_device="string", company_size="int")),
    "transactions": dict(pk=["transaction_id"], files=["transactions"], cols=dict(transaction_id="int", customer_id="int", subscription_id="int", product_id="int", txn_ts="timestamp", txn_type="string", amount_usd="float", cogs_usd="float", status="string")),
    "sessions": dict(pk=["session_id"], files=["sessions_acq", "sessions_prod"], cols=dict(session_id="int", visitor_id="int", customer_id="int", session_ts="timestamp", session_type="string", duration_sec="int", device="string", channel="any", campaign_id="int", region_id="int")),
    "events": dict(pk=["event_id"], files=["events"], cols=dict(event_id="int", session_id="int", customer_id="int", event_ts="timestamp", event_name="string", feature_name="string")),
    "subscriptions": dict(pk=["subscription_id"], files=["subscriptions"], cols=dict(subscription_id="int", customer_id="int", product_id="int", start_date="date", end_date="date", billing_cycle="string", seats="int", mrr_usd="float", status="string", cancel_reason="string")),
    "support_tickets": dict(pk=["ticket_id"], files=["support_tickets"], cols=dict(ticket_id="int", customer_id="int", created_ts="timestamp", resolved_ts="timestamp", category="string", priority="string", csat="int")),
    "marketing_spend": dict(pk=["campaign_id", "spend_date"], files=["marketing_spend_2024_2025H1", "marketing_spend_2025H2"], cols=dict(campaign_id="int", spend_date="date", spend_usd="float", impressions="int", clicks="int"),
                            aliases=dict(spend_usd=["spend", "spend_amount", "cost_usd", "cost"])),
    "marketing_campaigns": dict(pk=["campaign_id"], files=["marketing_campaigns"], cols=dict(campaign_id="int", campaign_name="string", channel="string", region_id="int", start_date="date", end_date="date", objective="string")),
    "experiments": dict(pk=["experiment_id"], files=["experiments"], cols=dict(experiment_id="int", experiment_name="string", hypothesis="string", primary_metric="string", start_date="date", end_date="date", traffic_pct="float", planned_split="float")),
    "experiment_events": dict(pk=["experiment_id", "customer_id"], files=["experiment_events"], cols=dict(experiment_id="int", customer_id="int", variant="string", assigned_ts="timestamp", converted="bool", revenue_30d_usd="float")),
    "regions": dict(pk=["region_id"], files=["regions"], cols=dict(region_id="int", country_code="string", country_name="string", market="string", price_index="float")),
    "products": dict(pk=["product_id"], files=["products"], cols=dict(product_id="int", product_name="string", product_type="string", unit_price="float", cogs_pct="float", launch_date="date")),
    "dates": dict(pk=["date_id"], files=["dates"], cols=dict(date_id="date", year="int", quarter="int", month="int", week_of_year="int", day_of_week="int", is_weekend="bool", is_holiday_period="bool"))}


@dataclass
class Rule:
    id: str; table: str; dimension: str; severity: str; action: str; desc: str
    frm: str                       # FROM ... WHERE ... selecting violating rows, base alias `t` (must expose t._rn)
    key: str = None                # SQL expression (over t) identifying the row for evaluation / quarantine log
    defect: str = None             # injected defect class this rule should detect (None = no injected counterpart)
    mode: str = "row"              # 'row' = every row; 'dupkey' = rows whose key occurs more than once (all copies)


WIN = "(SELECT min(date_id) FROM raw_dates)", "(SELECT max(date_id) FROM raw_dates)"
EXPECT = ("CASE WHEN t.txn_type IN ('new','renewal') THEN s.mrr_usd * (CASE WHEN s.billing_cycle = 'annual' THEN 12 ELSE 1 END) ELSE p.unit_price * r.price_index END")
TXN_JOINS = ("FROM raw_transactions t LEFT JOIN (SELECT DISTINCT ON (subscription_id) subscription_id, mrr_usd, billing_cycle FROM raw_subscriptions) s ON s.subscription_id = t.subscription_id "
             "LEFT JOIN raw_products p ON p.product_id = t.product_id LEFT JOIN (SELECT DISTINCT ON (customer_id) customer_id, region_id FROM raw_customers) c ON c.customer_id = t.customer_id "
             "LEFT JOIN raw_regions r ON r.region_id = c.region_id")

RULES = [
    # ---------------- uniqueness ----------------
    Rule("DUP_EVENTS", "events", "uniqueness", "high", "dedupe", "event_id occurs more than once", "FROM raw_events t WHERE t.event_id IN (SELECT event_id FROM raw_events GROUP BY 1 HAVING count(*) > 1)", "t.event_id", "events_duplicate", "dupkey"),
    Rule("DUP_TRANSACTIONS", "transactions", "uniqueness", "high", "dedupe", "transaction_id occurs more than once", "FROM raw_transactions t WHERE t.transaction_id IN (SELECT transaction_id FROM raw_transactions GROUP BY 1 HAVING count(*) > 1)", "t.transaction_id", "transactions_duplicate", "dupkey"),
    Rule("DUP_CUSTOMERS", "customers", "uniqueness", "high", "dedupe", "customer_id occurs more than once", "FROM raw_customers t WHERE t.customer_id IN (SELECT customer_id FROM raw_customers GROUP BY 1 HAVING count(*) > 1)", "t.customer_id", "customers_duplicate", "dupkey"),
    Rule("DUP_SESSIONS", "sessions", "uniqueness", "high", "dedupe", "session_id occurs more than once", "FROM raw_sessions t WHERE t.session_id IN (SELECT session_id FROM raw_sessions GROUP BY 1 HAVING count(*) > 1)", "t.session_id", None, "dupkey"),
    Rule("DUP_SPEND", "marketing_spend", "uniqueness", "high", "dedupe", "(campaign_id, spend_date) occurs more than once", "FROM raw_spend t WHERE (t.campaign_id, t.spend_date) IN (SELECT campaign_id, spend_date FROM raw_spend GROUP BY 1, 2 HAVING count(*) > 1)", "t.campaign_id || '|' || t.spend_date", None, "dupkey"),
    # ---------------- validity ----------------
    Rule("SESSION_DURATION_NONPOSITIVE", "sessions", "validity", "medium", "repair_null", "duration_sec <= 0 (impossible)", "FROM raw_sessions t WHERE t.duration_sec <= 0", "t.session_id", "sessions_negative_duration"),
    Rule("SESSION_DURATION_IMPOSSIBLE", "sessions", "validity", "medium", "repair_null", "duration_sec > 86,400 (longer than a day)", "FROM raw_sessions t WHERE t.duration_sec > 86400", "t.session_id", "sessions_impossible_duration"),
    Rule("TXN_AMOUNT_NONPOSITIVE", "transactions", "validity", "high", "quarantine", "amount_usd <= 0", "FROM raw_transactions t WHERE t.amount_usd <= 0", "t.transaction_id", "transactions_negative_amount"),
    Rule("TXN_DATE_BEFORE_WINDOW", "transactions", "validity", "high", "quarantine", "transaction date earlier than the first calendar date (e.g. epoch default)", f"FROM raw_transactions t WHERE CAST(t.txn_ts AS DATE) < {WIN[0]}", "t.transaction_id", "transactions_epoch_date"),
    Rule("TXN_DATE_AFTER_WINDOW", "transactions", "validity", "high", "quarantine", "transaction date later than the last calendar date (future-dated)", f"FROM raw_transactions t WHERE CAST(t.txn_ts AS DATE) > {WIN[1]}", "t.transaction_id", "transactions_future_date"),
    Rule("SESSION_TS_OUT_OF_WINDOW", "sessions", "validity", "high", "quarantine", "session date outside the calendar", f"FROM raw_sessions t WHERE CAST(t.session_ts AS DATE) NOT BETWEEN {WIN[0]} AND {WIN[1]}", "t.session_id"),
    Rule("EVENT_TS_OUT_OF_WINDOW", "events", "validity", "high", "quarantine", "event date more than a day outside the calendar (a session on the last day may legitimately spill past midnight)", f"FROM raw_events t WHERE CAST(t.event_ts AS DATE) NOT BETWEEN {WIN[0]} AND {WIN[1]} + 1", "t.event_id"),
    Rule("EVENT_OUTSIDE_SESSION_WINDOW", "events", "consistency", "medium", "flag", "event happens before its session starts or more than 24h after it", "FROM raw_events t JOIN (SELECT DISTINCT ON (session_id) session_id, session_ts FROM raw_sessions) s ON s.session_id = t.session_id WHERE t.event_ts < s.session_ts OR t.event_ts > s.session_ts + INTERVAL 1 DAY", "t.event_id"),
    Rule("SPEND_NEGATIVE", "marketing_spend", "validity", "high", "quarantine", "spend < 0", "FROM raw_spend t WHERE t.spend_usd < 0", "t.campaign_id || '|' || t.spend_date"),
    Rule("SUBSCRIPTION_NONPOSITIVE_MRR_OR_SEATS", "subscriptions", "validity", "high", "quarantine", "mrr_usd <= 0 or seats <= 0", "FROM raw_subscriptions t WHERE t.mrr_usd <= 0 OR t.seats <= 0", "t.subscription_id"),
    Rule("SUBSCRIPTION_END_BEFORE_START", "subscriptions", "validity", "high", "quarantine", "end_date <= start_date", "FROM raw_subscriptions t WHERE t.end_date IS NOT NULL AND t.end_date <= t.start_date", "t.subscription_id"),
    Rule("TICKET_RESOLVED_BEFORE_CREATED", "support_tickets", "validity", "medium", "quarantine", "resolved_ts earlier than created_ts", "FROM raw_support_tickets t WHERE t.resolved_ts < t.created_ts", "t.ticket_id"),
    Rule("EVENT_NAME_DOMAIN", "events", "validity", "medium", "quarantine", "event_name outside the allowed set", "FROM raw_events t WHERE t.event_name NOT IN ('project_created','invite_sent','feature_used','upgrade_viewed','checkout_started')", "t.event_id"),
    Rule("TXN_STATUS_DOMAIN", "transactions", "validity", "medium", "quarantine", "status outside succeeded / failed / refunded", "FROM raw_transactions t WHERE t.status NOT IN ('succeeded','failed','refunded')", "t.transaction_id"),
    Rule("CUSTOMER_SEGMENT_DOMAIN", "customers", "validity", "medium", "quarantine", "segment outside the allowed set", "FROM raw_customers t WHERE t.segment NOT IN ('Consumer','SMB','Mid-Market','Enterprise')", "t.customer_id"),
    # ---------------- business-rule consistency (reconciliation against reference data) ----------------
    Rule("TXN_AMOUNT_OUTLIER_VS_PRICE", "transactions", "outlier", "high", "quarantine", "amount more than 3x the price implied by the subscription (plan) or product catalogue (add-on)", f"{TXN_JOINS} WHERE t.amount_usd > 3 * {EXPECT}", "t.transaction_id", "transactions_100x_outlier"),
    Rule("TXN_AMOUNT_MINOR_MISMATCH", "transactions", "consistency", "info", "flag", "amount differs from the implied price by more than 1% (but is not an outlier)", f"{TXN_JOINS} WHERE t.amount_usd > 0 AND t.amount_usd <= 3 * {EXPECT} AND abs(t.amount_usd / nullif({EXPECT}, 0) - 1) > 0.01", "t.transaction_id"),
    Rule("TXN_BEFORE_SIGNUP", "transactions", "consistency", "medium", "flag", "transaction date earlier than the customer's signup date", "FROM raw_transactions t JOIN (SELECT DISTINCT ON (customer_id) customer_id, signup_date FROM raw_customers) c ON c.customer_id = t.customer_id WHERE CAST(t.txn_ts AS DATE) >= (SELECT min(date_id) FROM raw_dates) AND CAST(t.txn_ts AS DATE) < c.signup_date", "t.transaction_id"),
    Rule("EVENT_FEATURE_NAME_CONSISTENCY", "events", "consistency", "medium", "flag", "feature_name must be present exactly when event_name = 'feature_used'", "FROM raw_events t WHERE (t.event_name = 'feature_used') <> (t.feature_name IS NOT NULL)", "t.event_id"),
    Rule("CUSTOMER_SIGNUP_DATE_TS_MISMATCH", "customers", "consistency", "medium", "flag", "signup_date differs from the date of signup_ts", "FROM raw_customers t WHERE t.signup_date <> CAST(t.signup_ts AS DATE)", "t.customer_id"),
    Rule("SPEND_CLICKS_EXCEED_IMPRESSIONS", "marketing_spend", "consistency", "info", "flag", "clicks > impressions", "FROM raw_spend t WHERE t.clicks > t.impressions", "t.campaign_id || '|' || t.spend_date"),
    # ---------------- referential integrity ----------------
    Rule("EVENT_ORPHAN_CUSTOMER", "events", "consistency", "high", "quarantine", "event refers to a customer that does not exist", "FROM raw_events t WHERE t.customer_id NOT IN (SELECT customer_id FROM raw_customers)", "t.event_id", "events_orphan_customer"),
    Rule("EVENT_ORPHAN_SESSION", "events", "consistency", "high", "quarantine", "event refers to a session that does not exist", "FROM raw_events t WHERE t.session_id NOT IN (SELECT session_id FROM raw_sessions)", "t.event_id"),
    Rule("SESSION_ORPHAN_CUSTOMER", "sessions", "consistency", "high", "quarantine", "session refers to a customer that does not exist", "FROM raw_sessions t WHERE t.customer_id IS NOT NULL AND t.customer_id NOT IN (SELECT customer_id FROM raw_customers)", "t.session_id"),
    Rule("TXN_ORPHAN_CUSTOMER", "transactions", "consistency", "high", "quarantine", "transaction refers to a customer that does not exist", "FROM raw_transactions t WHERE t.customer_id NOT IN (SELECT customer_id FROM raw_customers)", "t.transaction_id"),
    Rule("TXN_ORPHAN_SUBSCRIPTION", "transactions", "consistency", "high", "quarantine", "transaction refers to a subscription that does not exist", "FROM raw_transactions t WHERE t.subscription_id NOT IN (SELECT subscription_id FROM raw_subscriptions)", "t.transaction_id"),
    Rule("SUBSCRIPTION_ORPHAN_CUSTOMER", "subscriptions", "consistency", "high", "quarantine", "subscription refers to a customer that does not exist", "FROM raw_subscriptions t WHERE t.customer_id NOT IN (SELECT customer_id FROM raw_customers)", "t.subscription_id"),
    Rule("TICKET_ORPHAN_CUSTOMER", "support_tickets", "consistency", "medium", "quarantine", "ticket refers to a customer that does not exist", "FROM raw_support_tickets t WHERE t.customer_id NOT IN (SELECT customer_id FROM raw_customers)", "t.ticket_id"),
    Rule("SPEND_ORPHAN_CAMPAIGN", "marketing_spend", "consistency", "high", "quarantine", "spend refers to a campaign that does not exist", "FROM raw_spend t WHERE t.campaign_id NOT IN (SELECT campaign_id FROM raw_marketing_campaigns)", "t.campaign_id || '|' || t.spend_date"),
    Rule("EXPERIMENT_EVENT_ORPHAN", "experiment_events", "consistency", "high", "quarantine", "assignment refers to a missing customer or experiment", "FROM raw_experiment_events t WHERE t.customer_id NOT IN (SELECT customer_id FROM raw_customers) OR t.experiment_id NOT IN (SELECT experiment_id FROM raw_experiments)", "t.experiment_id || '|' || t.customer_id"),
    # ---------------- completeness ----------------
    Rule("SPEND_IMPRESSIONS_MISSING", "marketing_spend", "completeness", "low", "repair_null", "impressions missing (kept as NULL, never imputed)", "FROM raw_spend t WHERE t.impressions IS NULL", "t.campaign_id || '|' || t.spend_date", "marketing_spend_null_impressions"),
    Rule("SESSION_REGION_MISSING", "sessions", "completeness", "medium", "repair_reference", "region_id missing (restored from the customer's region when the session belongs to a known customer)", "FROM raw_sessions t WHERE t.region_id IS NULL", "t.session_id", "sessions_null_region"),
    Rule("SESSION_DEVICE_MISSING", "sessions", "completeness", "medium", "flag", "device missing (tracking loss; cannot be restored, reported as 'unknown')", "FROM raw_sessions t WHERE t.device IS NULL", "t.session_id", "sessions_null_device"),
    Rule("CUSTOMER_COMPANY_SIZE_MISSING", "customers", "completeness", "low", "flag", "company_size missing for a non-Consumer customer", "FROM raw_customers t WHERE t.segment <> 'Consumer' AND t.company_size IS NULL", "t.customer_id")]

TABLE_VIEW = {"customers": "raw_customers", "transactions": "raw_transactions", "sessions": "raw_sessions", "events": "raw_events", "subscriptions": "raw_subscriptions", "support_tickets": "raw_support_tickets",
              "marketing_spend": "raw_spend", "marketing_campaigns": "raw_marketing_campaigns", "experiments": "raw_experiments", "experiment_events": "raw_experiment_events", "regions": "raw_regions", "products": "raw_products", "dates": "raw_dates"}
