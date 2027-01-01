"""Question -> parsed intent -> vetted tool -> evidence bundle -> deterministic draft -> verification -> (optional) LLM rewrite -> verification -> answer."""
import time
from api import services as S
from api.assistant import nlu, tools, compose
from api.assistant.verify import verify
from api.assistant.llm import NoLLM

CAPABILITIES = ["Why did revenue change last month?", "What caused the conversion drop?", "Which segment has the highest churn?", "Should we ship experiment 5?",
                "What is the revenue forecast?", "Which KPI should management prioritize?", "Any anomalies in visits recently?", "How is CAC calculated?", "What is the current MRR churn?"]


def ask(ctx, question: str, use_llm=False, llm=None):
    t0 = time.time(); llm = llm or NoLLM(); n_sql0 = len(ctx.con.executed); question = (question or "").strip()[:500]
    P = nlu.parse(question, ctx.as_of, S.experiments(ctx))
    out = dict(question=question, intent=P.intent, parsed=dict(kpi=P.kpi, dimension=P.dimension, filter=list(P.dim_filter) if P.dim_filter else None,
               period=None if not P.period else dict(label=P.period["label"], start=str(P.period["start"].date()), end=str(P.period["end"].date())), experiment_id=P.experiment_id),
               as_of=str(ctx.as_of.date()), mode="template", evidence=[], assumptions=[], sources=[], sql=[], clarification=None, verification=None, llm=dict(used=False, rejected=False, issues=[]))
    if P.intent == "unsupported":
        out.update(answer="I can answer questions about the KPIs in this warehouse (what changed and which slices carry it, rankings by segment, forecasts, experiment decisions, anomalies, KPI definitions and health). "
                          "I can't answer that one. Try: " + " | ".join(CAPABILITIES[:4]), mode="refusal"); out["elapsed_s"] = round(time.time() - t0, 2); return out
    try:
        R = tools.TOOLS[P.intent](ctx, P)
    except (ValueError, KeyError) as ex:
        out.update(answer=f"I could not run that analysis: {ex}", mode="error"); out["elapsed_s"] = round(time.time() - t0, 2); return out
    if R.clarification or (P.intent == "experiment_decision" and P.clarification):
        c = R.clarification or P.clarification; out.update(answer=f"{c['reason']} Options: " + "; ".join(c["options"]), clarification=c, mode="clarification"); out["elapsed_s"] = round(time.time() - t0, 2); return out
    draft = compose.compose(P, R, ctx); rep = verify(draft, R.bundle)
    if not rep.ok:                                           # a composer bug must never reach the user as an unverified answer
        out.update(answer="I could not produce a verified answer for that question.", mode="error", verification=dict(ok=False, numbers_checked=rep.numbers_checked, issues=rep.issues)); return out
    answer, mode = draft, "template"
    if use_llm and llm.available:
        cand = llm.rewrite(question, R.bundle.json(), draft); out["llm"]["used"] = True
        if cand:
            r2 = verify(cand, R.bundle)
            if r2.ok: answer, mode, rep = cand, "llm_verified", r2
            else: mode = "template_fallback"; out["llm"].update(rejected=True, issues=[dict(code=i["code"], detail=str(i["detail"])) for i in r2.issues][:6])
        else: mode = "template_fallback"; out["llm"].update(rejected=True, issues=[dict(code="no_response", detail="LLM returned nothing")])
    out.update(answer=answer, mode=mode, verification=dict(ok=rep.ok, numbers_checked=rep.numbers_checked, issues=[]), evidence=[e.public() for e in R.bundle.items], assumptions=[a for a in R.assumptions if a],
               sources=R.sources, sql=ctx.con.executed[n_sql0:][:12], elapsed_s=round(time.time() - t0, 2)); return out
