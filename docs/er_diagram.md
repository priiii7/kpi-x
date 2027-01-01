# KPI-X Data Model

```mermaid
erDiagram
    regions ||--o{ customers : "region_id"
    regions ||--o{ marketing_campaigns : "region_id (NULL=global)"
    regions ||--o{ sessions : "region_id"
    dates ||--o{ customers : "signup_date"
    dates ||--o{ transactions : "txn_date"
    dates ||--o{ sessions : "session_date"
    dates ||--o{ marketing_spend : "spend_date"
    dates ||--o{ subscriptions : "start_date"
    marketing_campaigns ||--o{ marketing_spend : "campaign_id"
    marketing_campaigns ||--o{ customers : "acquisition_campaign_id"
    marketing_campaigns ||--o{ sessions : "campaign_id"
    customers ||--o{ subscriptions : "customer_id"
    customers ||--o{ transactions : "customer_id"
    customers ||--o{ sessions : "customer_id (NULL=anonymous)"
    customers ||--o{ events : "customer_id"
    customers ||--o{ support_tickets : "customer_id"
    customers ||--o{ experiment_events : "customer_id"
    products ||--o{ subscriptions : "product_id (plan)"
    products ||--o{ transactions : "product_id"
    subscriptions ||--o{ transactions : "subscription_id"
    sessions ||--o{ events : "session_id"
    experiments ||--o{ experiment_events : "experiment_id"
```

Full DDL (types, PK/FK, CHECKs, indexes): `sql/schema.sql`.

## Normalization decisions

| Decision | Why | Trade-off |
|---|---|---|
| Star-ish, 3NF dimensions (`regions`, `products`, `customers`, `marketing_campaigns`, `dates`) | KPI SQL joins facts to a handful of small dimensions; slicing by country/segment/channel is the core RCA operation | Slight join cost vs a wide denormalised table |
| `dates` calendar table | Enables gap-free time series (days with 0 rows), holiday/weekend flags for seasonality-aware detection | Extra join |
| `customers` holds *signup-time attributes only* (region, segment, channel, device) | Dimensions used for root-cause must be immutable, otherwise a customer "moves" between slices and contributions stop adding up | Plan changes / segment upgrades would need an SCD-2 table in production |
| Free tier = **no subscription row** | Avoids 300k identical 'Free' rows; paid conversion = existence of a subscription | Free-tier cohorts need an anti-join |
| Add-ons are transactions with `product_id` of type addon, parented to a plan subscription | Keeps `subscriptions` one-row-per-plan so MRR/churn are unambiguous | Add-on churn is inferred from transaction gaps |
| `sessions` includes anonymous acquisition visits (`customer_id` NULL) | Funnel top (traffic -> signup) needs the denominator; conversion KPI = signups / visits | Table is dominated by acquisition rows |
| `experiment_events` = one row per enrolled customer (assignment + outcome) | Simplest correct shape for a two-arm analysis; SRM check is `count(*) by variant` | Real systems log exposure and outcome separately; documented simplification |
| Surrogate integer keys, money as `DECIMAL(12,2)`, timestamps UTC | No float money error; deterministic joins | None significant |
| Constraints (`CHECK`, `REFERENCES`) enforced in the warehouse; defects live in the **raw** layer | Data-quality module (Phase 4) detects defects in raw, the warehouse proves they were handled | Loader must reject/quarantine rows |
