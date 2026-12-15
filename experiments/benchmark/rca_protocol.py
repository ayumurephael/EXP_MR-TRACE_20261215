# Frozen SRSA 2016k sweep, December 6, 2026. No historical scores.
FIELDS = {'AERCA': ['AC@1', 'AC@3', 'Avg@10', '整段 Avg@10', 'AC* Avg@500', 'AC*@1', 'AC*@100'], 'SLRCA': ['AC@1', 'AC@3', 'AC@5', 'AC@10', 'Avg@10', 'MRR'], 'SPARCE': ['Recall@3', 'Recall@5', 'CW-RCS@3', 'CW-RCS@5', 'TemporalHM@3', 'TemporalHM@5'], 'core': ['Hit@1', 'MRR', 'AP', 'Recall@3', 'AC@3', 'AC@5', 'Avg@10', 'Recall@1', 'AC@1', 'Avg@1', 'Avg@3', 'Recall@5', 'Avg@5', 'Recall@10', 'AC@10', 'event-HR@100%', 'event-NDCG@100%', 'event-HR@150%', 'event-NDCG@150%']}
PANELS = {
    ('AERCA', 'linear-seed-0'): (100, 'a3a9f06fc6a4b90d652d877b965cb5c1ae3e8c4f961f8b263ea05571e3e21309'),
    ('AERCA', 'linear-seed-1'): (100, 'dedeeb03142fa9989ef0c86a1b3a3fb773ac4f05d8164ba67ae4ffedc56d05d9'),
    ('AERCA', 'linear-seed-2'): (100, 'cb469f84e546e46858a0acdd7ac58d3b393ba1c542c0a99d3b7ea0997d82eb19'),
    ('AERCA', 'linear-seed-3'): (100, 'ee230e9c90c71affe1811454f3e0b51ac5a0bbdd45f02a6bb634b170b4c07443'),
    ('AERCA', 'linear-seed-4'): (100, 'a1b750b7f5431aa10a08bf0f8d5adec4124faaf372f59e6c828f77c6a066a8d8'),
    ('AERCA', 'lorenz96-seed-0'): (100, '60b421628e8777673f40affbbd72a907ebd16be2bac1252481623d248912aca2'),
    ('AERCA', 'lorenz96-seed-1'): (100, 'b30da8b39a7c807fb4f7bf77b33679b2763377acafb966a631a030529bfc3502'),
    ('AERCA', 'lorenz96-seed-2'): (100, 'e52d3ce80a412029bf664e5cae58057017f90c152b2f20f96913ec4f90a07cf9'),
    ('AERCA', 'lorenz96-seed-3'): (100, '9eac80d199f7cbe6dda58269e146c5c323ad420729a4e78e701d645991d79183'),
    ('AERCA', 'lorenz96-seed-4'): (100, 'af3c67e613cb18dc7b9326a07668409c3ab9544181149f19b15d199dea13eb7b'),
    ('AERCA', 'lotka_volterra-seed-0'): (100, 'ec876a8c8fc3e27f3d976fa615cb04e13a5ab83e44683e2a84fc1708e2e43d41'),
    ('AERCA', 'lotka_volterra-seed-1'): (100, 'e66459471cd7e503c9c23fa5e1128ac18978a3e23971db6d6d123767e9b4b45a'),
    ('AERCA', 'lotka_volterra-seed-2'): (100, 'e0be88dde9759cb0e2e4306b8cbf8f4165847a8038c621fef943ab1cb0217cd4'),
    ('AERCA', 'lotka_volterra-seed-3'): (100, '7b2e2260a9a0b914a5a1911d171175e9bb38007b6fc794c56184f848e948a250'),
    ('AERCA', 'lotka_volterra-seed-4'): (100, '01e48f48ee152626869d0f429f062cb887c4e9a5f89806b271f2b70abbfeb619'),
    ('AERCA', 'msds-window-1'): (101, 'c0e77e007792bbd807423faaecc61a3a4eab0ae0ade30e5176e7cd99a602c1fb'),
    ('AERCA', 'msds-window-7'): (23, 'cda5a03dd7b7867fe368cc26081fa72c71c7beaa9de46b86eaf88dfecf95e2ac'),
    ('AERCA', 'nonlinear-seed-0'): (100, '3d2564ef9b618ff9af12687d7b45120691d07e3ae50c39664e5069ca2c1300b6'),
    ('AERCA', 'nonlinear-seed-1'): (100, 'b50a16d7290d1f3ddcd4b5fa13b352e19df6fc3ceb5fbd6c25988670362fee8d'),
    ('AERCA', 'nonlinear-seed-2'): (100, '733478c1501176eaba3796bdb294dff8cf9bfc5f563056314debd56b2ab12a7c'),
    ('AERCA', 'nonlinear-seed-3'): (100, '2f31b6e23d71bc837c1cbe39bfffe78f92da240772cc169543218c5bd2370fe3'),
    ('AERCA', 'nonlinear-seed-4'): (100, '65dfed6a84e0e7a619884eb9fd253d13f0b83d405fcdb263157df4bd41f28d5d'),
    ('SLRCA', 'MSDS-fixed'): (23, 'd6d0aa47679c033e7e60e8ca93a3d1e6af9f43abf27eb57558c9b901bbafff28'),
    ('SLRCA', 'linear-0'): (100, '9dab0612c9ac1ed1740b1f6ed3996c763f683c257a1215a79c94b7cb8d4341b7'),
    ('SLRCA', 'linear-1'): (100, '76d992d4479d3deac9a529db6990a376fac5be5d4b20d9b173e6c3b4237cf616'),
    ('SLRCA', 'linear-2'): (100, '267d4bd2de1da8801983b3502728b9946462e8458aaa8045ad489b17601d3d05'),
    ('SLRCA', 'lorenz96-0'): (100, '21b72b1b14d19480d3392f5b2fc0171730d3519d3d3edac7a4c7ca0b509be92d'),
    ('SLRCA', 'lorenz96-1'): (100, 'f4bf3e62ba2b211d8e9e81d58268a18dc8fd2c32624dae18e3d88eb4f5567baa'),
    ('SLRCA', 'lorenz96-2'): (100, 'f402537b2d026a3d73f6577cb08e44aa37e49cc1625ac24e7d0d2b773c5f4b47'),
    ('SLRCA', 'lotka_volterra-0'): (100, '8d8b86a8376f71ae71813f156db198d462f61ac78334e88825310603ff092d87'),
    ('SLRCA', 'lotka_volterra-1'): (100, '23c38c64dc6a6df5dc031d238dade64ea8bc6c63f0ff6d1166b8664125eb3610'),
    ('SLRCA', 'lotka_volterra-2'): (99, '20476d0ca5398a3416a3dc4fb9d455ef4feb360852501edc19d189aa75919b43'),
    ('SLRCA', 'nonlinear-0'): (100, 'bd5a14aa7654f8dc76b005157c9c380fe048192ad1aa77213e40c8462c68f3e3'),
    ('SLRCA', 'nonlinear-1'): (100, '5350daf39d984b5b5785bfca8f707d30f1c465f701bfaf9fda1dccd5f04d564f'),
    ('SLRCA', 'nonlinear-2'): (100, 'e17447805ec54889b76f82ab0f7f6c3fd157b76d6c60cb63215c99c3040e0ded'),
    ('SPARCE', 'MSDS'): (577, 'e707d70960da70b0dfbeb1adb51a684a02ce102c5e4289ba67a5db76314a1363'),
    ('SPARCE', 'SMD'): (325, 'e707d70960da70b0dfbeb1adb51a684a02ce102c5e4289ba67a5db76314a1363'),
    ('core', 'msds'): (577, 'a89c67a501819076304e47355494d4c72d2acf378275fef76da881b3d3bd6efc'),
    ('core', 'msds-direct-service-logs'): (29, '713ba3cec4e178f8e2326608a28ce3a3f9ffa152100dea268c62189ae2369a18'),
    ('core', 'swat-thuml'): (35, 'cc82cad5964af62bcfd28ec6d7c8c9a4ebf088bf834d1eceece5f226f1f58854'),
    ('core', 'wadi-a2'): (11, '3845e5e45e8e6db5c3c59c432c3023726184970ec71daf47e6d3834450fc8024'),
}
SELECT = ['msds-direct-service-logs', 'swat-thuml', 'wadi-a2']

import math
import statistics

ARCH = {"trace":"srsa-acer-gru-w256-v1", "mr":"mr-trace-w256-atf-stats-v1"}
NAMES = {"trace":"TRACE", "mr":"Multi-resolution TRACE"}
STEPS = tuple(range(16000,24001,1000))

def row(suite,panel,n,sha,metrics):
    if PANELS[suite,panel] != (n,sha):
        raise ValueError(f"{suite}/{panel} is not the registered panel: {n}, {sha}")
    measured={k:metrics[k] for k in FIELDS[suite]}
    if any(v is not None and not (math.isfinite(v) and 0<=v<=1+1e-8) for v in measured.values()):
        raise ValueError(f"Invalid scores: {suite}/{panel}")
    return dict(suite=suite,panel=panel,count=n,panel_sha256=sha,metrics=measured)

def select(rows):
    scored={}
    for r in rows:
        key=(r["suite"],r["panel"])
        if key in scored:
            raise ValueError(f"duplicate panel {key}")
        scored[key]=row(*key,r['count'],r['panel_sha256'],r['metrics'])['metrics']
    if all(("core",key) in scored for key in SELECT):
        return statistics.fmean(scored["core",key]["MRR"] for key in SELECT)
    return None

def winners(records):
    result={}
    for key in ARCH:
        candidates=[r for r in records if r['model']==key and r["selection_mrr"] is not None]
        if candidates:
            result[key]=min(candidates,key=lambda r:(-r["selection_mrr"],r["step"]))
    return result
