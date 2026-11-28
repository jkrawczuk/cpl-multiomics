"""Paired effect sizes, resource accounting and manuscript/report artifacts."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/cpl-matplotlib')
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.artifacts.io import save_json
from ..analysis.preselection import summarize, sensitivity_rows, apply_primary_holm, reused_full_models, METRICS
from .labels import view_label

METHOD_EN={'full':'All QC features','variance':'Variance','anova':'ANOVA'}
METHOD_PL={'full':'Pełna pula QC','variance':'Wariancja','anova':'ANOVA'}



def number(value,language='en',digits=3):
    text=f'{value:.{digits}f}'
    return text.replace('.',',') if language=='pl' else text


def metric_cell(value,language):return '$'+number(value['mean'],language)+r'\pm'+number(value['sd'],language)+'$'


def effect_cell(value,language):
    if value['ci95'] is None:return number(value['mean'],language)
    lo,hi=value['ci95']
    separator=r';\,' if language=='pl' else r',\,'
    return rf"${number(value['mean'],language)}\;[{number(lo,language)}{separator}{number(hi,language)}]$"


def quality_table(primary,language):
    methods=METHOD_PL if language=='pl' else METHOD_EN
    lines=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{llrrrr}\toprule',
           ('Widok & Wariant & BA & ACC & F1 & AUROC' if language=='pl' else 'View & Features & BA & ACC & F1 & AUROC')+r'\\\midrule']
    for view in primary[0]['views'] if primary else ():
        for selector in ('full','variance','anova'):
            source=next((r for r in primary if selector=='full' or r['selector']==selector),None)
            if source is None:continue
            values=source['views'][view]['full' if selector=='full' else 'selected']
            lines.append(view_label(view,language,concatenation=True)+' & '+methods[selector]+' & '+' & '.join(metric_cell(values[m],language) for m in METRICS)+r' \\')
        lines.append(r'\addlinespace')
    count=primary[0]['completed_folds'];k=primary[0]['k']
    unchanged=[]
    for view,row in primary[0]['views'].items():
        if view=='early_all' or row['input_features_selected']>=k:continue
        if language=='pl':unchanged.append(f"{view_label(view,language)} zachowuje {row['input_features_selected']} cech.")
        else:unchanged.append(f"all {row['input_features_selected']} {view_label(view,language)} features remain.")
    retained=(' '.join(unchanged)+' ') if unchanged else ''
    caption=(f'Główne porównanie: {count} sparowanych zewnętrznych foldów, średnia i SD. Preselekcja top-{k} na omikę; '+retained+'SD nie jest przedziałem ufności.' if language=='pl' else
             f'Primary comparison over {count} paired outer folds (mean and SD). Filters retain up to {k:,} features per omics; '+retained+'Fold SD is descriptive, not a confidence interval.')
    lines+=[r'\bottomrule\end{tabular}',r'\caption{'+caption+r'}\label{tab:paired-quality}\end{table}\FloatBarrier']
    return '\n'.join(lines)


def effect_table(primary,language,fixed=False):
    methods=METHOD_PL if language=='pl' else METHOD_EN
    lines=[r'\begin{table}[htbp]\centering\small\begin{tabular}{llrr}\toprule',
      (r'Widok & Filtr & $\Delta$ BA [95\% CI] & $\Delta$ AUROC [95\% CI]' if language=='pl' else
       r'View & Filter & $\Delta$ BA [95\% CI] & $\Delta$ AUROC [95\% CI]')+r'\\\midrule']
    for view in primary[0]['views'] if primary else ():
        for row in primary:
            effects=row['views'][view]['difference_matched_C' if fixed else 'difference_full_minus_selected']
            lines.append(view_label(view,language,concatenation=True)+' & '+methods[row['selector']]+' & '+effect_cell(effects['balanced_accuracy'],language)+' & '+effect_cell(effects['auroc'],language)+r' \\')
    caption=('Różnice full minus preselekcja. '+('Wspólne C wybrane przez full.' if fixed else 'Każdy wariant wybiera własne C w treningu.')+' Przybliżone skorygowane CI uwzględniają nakładanie treningów; nie są testem równoważności.' if language=='pl' else
             'Full minus filtered performance. '+('Both models use C selected by the full-feature pipeline.' if fixed else 'Each pipeline selects C independently within training.')+' Approximate corrected intervals account for training overlap; they do not establish equivalence.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}\FloatBarrier'];return '\n'.join(lines)


def cost_tables(primary,language):
    methods=METHOD_PL if language=='pl' else METHOD_EN;source=primary[0]
    variants=[('full',source['full_cost'],source['full_peak_RSS_bytes'])]+[(p['selector'],p['selected_cost'],p['selected_peak_RSS_bytes']) for p in primary]
    lines=[r'\begin{table}[htbp]\centering\small\begin{tabular}{lrrrrr}\toprule',
       ('Wariant & Ranking [s] & Skale [s] & CPL [s] & Inne [s] & Suma [s]' if language=='pl' else
        'Features & Ranking [s] & Scaling [s] & CPL [s] & Other [s] & Sum [s]')+r'\\\midrule']
    for name,cost,peak in variants:
        lines.append(methods[name]+' & '+' & '.join(number(cost[m],language,1) for m in
         ('selection_seconds','scaling_seconds','CPL_fit_seconds','other_core_seconds','comparable_operation_wall_seconds'))+r' \\')
    caption=('Suma czasu operacji po procesach, nie czas oczekiwania przy dwóch workerach. Ranking obejmuje zapis statystyk. Dodatkowe kontrole wspólnego C i poprzednia późna agregacja są wyłączone.' if language=='pl' else
             'Cumulative operation wall time across workers, not elapsed user waiting time. Ranking includes statistic serialization. Matched-C controls and the previous late-aggregation phases are excluded.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}']
    lines+=[r'\begin{table}[htbp]\centering\small\begin{tabular}{lrrr}\toprule',
       ('Wariant & Podstawowe CPL & Kontrole C & Maks. RSS [GiB]' if language=='pl' else 'Features & Primary CPL fits & Extra matched-C fits & Peak RSS [GiB]')+r'\\\midrule']
    for name,cost,peak in variants:lines.append(methods[name]+f" & {cost['primary_CPL_fits']} & {cost['matched_C_extra_fits']} & "+number(peak/2**30,language,2)+r' \\')
    caption=('Systemowy szczyt RSS osobnego procesu foldu, włącznie z pełnym zadaniem. Referencja full pochodzi z wcześniejszego uruchomienia na tej samej maszynie, przy tych samych dwóch workerach. Nie jest to przeplatany benchmark.' if language=='pl' else
             'OS peak RSS of a fresh fold process, including its complete task. The full-feature reference was measured in the preceding run on the same machine with two workers; this is not a newly interleaved benchmark.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}\FloatBarrier'];return '\n'.join(lines)


def retention_table(primary,language):
    methods=METHOD_PL if language=='pl' else METHOD_EN
    lines=[r'\begin{table}[htbp]\centering\small\begin{tabular}{llrrr}\toprule',
       ('Widok & Filtr & Aktywne full & Odrzucone & Udział masy L1' if language=='pl' else 'View & Filter & Active in full & Excluded & Excluded L1 mass')+r'\\\midrule']
    for view in primary[0]['views'] if primary else ():
        for case in primary:
            row=case['views'][view]
            lines.append(view_label(view,language,concatenation=True)+' & '+methods[case['selector']]+' & '+' & '.join(number(row[key],language,1 if 'fraction' not in key else 3) for key in
             ('full_active_coefficients_mean','full_active_coefficients_excluded_mean','excluded_L1_fraction_mean'))+r' \\')
    caption=('Średnie po foldach. Aktywna cecha: w pełnym modelu $|w|>10^{-8}$. Filtr liczony tylko na treningu. Odrzucenie aktywnej cechy nie dowodzi jej niezbędności ani mechanizmu biologicznego.' if language=='pl' else
             'Fold means. Active denotes $|w|>10^{-8}$ in the full-feature model. Filters use training data only. Exclusion of an active feature is not evidence of its causal role or necessity for prediction.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}\FloatBarrier'];return '\n'.join(lines)


def sensitivity_table(cases,language):
    methods=METHOD_PL if language=='pl' else METHOD_EN
    lines=[r'\begin{table}[htbp]\centering\small\begin{tabular}{rlrrrr}\toprule',
       ('$k$ & Filtr & Full BA & Filtr BA & Full AUROC & Filtr AUROC' if language=='pl' else '$k$ & Filter & Full BA & Filtered BA & Full AUROC & Filtered AUROC')+r'\\\midrule']
    points=sensitivity_rows(cases)
    for point in points:
        values=[point[side][metric] for metric in ('balanced_accuracy','auroc') for side in ('full','selected')]
        lines.append(str(point['k'])+' & '+methods[point['selector']]+' & '+' & '.join(number(value,language) for value in values)+r' \\')
    limit=points[0]['folds'] if points else 0
    fold_word='pięć' if limit==5 else str(limit)
    primary_k=next((case['k'] for case in cases if case['role']=='primary'),cases[0]['k'] if cases else 0)
    caption=(f'Czułość progu dla konkatenacji, wyłącznie pierwsze {fold_word} identycznych foldów. K={primary_k} jest tu podzbiorem analizy głównej. Nie wybieramy najlepszego k na teście.' if language=='pl' else
             f'Concatenation sensitivity using exactly the same first {"five" if limit==5 else limit} outer folds. The k={primary_k:,} row is a subset of the primary analysis. No k is selected using test performance.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}\FloatBarrier'];return '\n'.join(lines)


def control_table(cases,language):
    methods=METHOD_PL if language=='pl' else METHOD_EN
    lines=[r'\begin{table}[htbp]\centering\small\begin{tabular}{llrrrr}\toprule',
       ('Protokół & Wariant & BA & ACC & F1 & AUROC' if language=='pl' else 'Protocol & Features & BA & ACC & F1 & AUROC')+r'\\\midrule']
    primary_k=next((case['k'] for case in cases if case['role']=='primary'),cases[0]['k'] if cases else None)
    for protocol in ('site','permutation'):
        group=[c for c in cases if c['protocol']==protocol and c['k']==primary_k]
        if not group:continue
        for method in ('full','variance','anova'):
            case=next((r for r in group if method=='full' or r['selector']==method),None)
            if case is None:continue
            row=case['views']['early_all']['full' if method=='full' else 'selected']
            lines.append(protocol+' & '+methods[method]+' & '+' & '.join(metric_cell(row[m],language) for m in METRICS)+r' \\')
    caption=('Kontrole dla konkatenacji; po pięć sparowanych foldów. Site rozdziela źródła próbek również w treningu wewnętrznym. Jedna permutacja nie jest testem istotności.' if language=='pl' else
             'Concatenation controls with five paired folds each. Site groups are disjoint in both outer and inner splits. A single permutation is a sanity check, not a significance test.')
    lines+=[r'\bottomrule\end{tabular}\caption{'+caption+r'}\end{table}\FloatBarrier'];return '\n'.join(lines)


def figures(cases,target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    main=[r for r in cases if r['protocol']=='main']
    points=sensitivity_rows(main)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for selector,color in [('variance','#b16b1b'),('anova','#287a58')]:
        group=[point for point in points if point['selector']==selector]
        for ax,metric in zip(axes,('balanced_accuracy','auroc')):
            xx=[];yy=[];full=[]
            for point in group:
                xx.append(point['input_features'])
                yy.append(point['selected'][metric])
                full.append(point['full'][metric])
            if xx:ax.plot(xx,yy,'o-',label=METHOD_EN[selector],color=color)
            if full and selector=='variance':ax.axhline(full[0],color='#215c92',linestyle='--',label='All QC features')
            ax.set_xscale('log');ax.set_xlabel('Retained concatenated features');ax.grid(alpha=.2)
    axes[0].set_ylabel('Balanced accuracy');axes[1].set_ylabel('AUROC');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(target/'sensitivity.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    plan=json.loads(Path('configs/preselection-comparison.json').read_text());cases=[]
    for c in plan['cases']:
        if not (Path(c['output'])/'config.json').exists():continue
        summary=summarize(c)
        if summary:
            if 'new_CPL_fits' not in summary:raise ValueError('This narrative template requires CPL results')
            cases.append(summary)
    complete=len(cases)==len(plan['cases']) and all(c['complete'] and c['verification'] and c['verification']['status']=='passed' for c in cases)
    if args.require_complete and not complete:raise ValueError('Planned comparisons are incomplete or unverified')
    primary=[c for c in cases if c['role']=='primary']
    apply_primary_holm(cases)
    summary={'status':'complete_verified' if complete else 'in_progress','generated_utc':datetime.now(timezone.utc).isoformat(),
        'plan_sha256':file_hash('configs/preselection-comparison.json'),'cases':cases,
        'new_CPL_fits':sum(c['new_CPL_fits'] for c in cases),
        'new_verified_CPL_models':sum(c['verification']['models_replayed'] for c in cases if c['verification']),
        'reused_full_QC_models':reused_full_models(cases),'note':'Paired exploratory study; no inference that nonsignificance proves equivalence.'}
    save_json('docs/preselection-summary.json',summary)
    for language,folder in [('en',Path('manuscript/generated')),('pl',Path('report/generated/preselection'))]:
        folder.mkdir(parents=True,exist_ok=True)
        if not primary:continue
        (folder/'quality.tex').write_text(quality_table(primary,language)+'\n')
        (folder/'effects.tex').write_text(effect_table(primary,language)+'\n')
        (folder/'fixed-C.tex').write_text(effect_table(primary,language,True)+'\n')
        (folder/'costs.tex').write_text(cost_tables(primary,language)+'\n')
        (folder/'retention.tex').write_text(retention_table(primary,language)+'\n')
        (folder/'sensitivity.tex').write_text(sensitivity_table([c for c in cases if c['protocol']=='main'],language)+'\n')
        (folder/'controls.tex').write_text(control_table(cases,language)+'\n')
        status=('All planned comparisons and independent checks are complete.' if language=='en' else 'Zakończono wszystkie zaplanowane porównania i niezależne kontrole.') if complete else ('Computations or independent checks are incomplete; results are provisional.' if language=='en' else 'Obliczenia lub weryfikacja trwają; wyniki są częściowe.')
        (folder/'status.tex').write_text(r'\textbf{'+status+'}\n')
        texts=[]
        for c in primary:
            d=c['views']['early_all']['difference_full_minus_selected']['balanced_accuracy']
            if language=='en':texts.append(f"For concatenation, full minus {METHOD_EN[c['selector']]} yielded a mean BA difference of {number(d['mean'])}, with corrected approximate 95\\% interval {effect_cell(d,language)}. The exploratory Holm-adjusted p-value was {number(c.get('primary_BA_Holm_p_approx',1.),digits=4)}. A confidence interval spanning zero does not establish equivalence.")
            else:texts.append(f"Dla konkatenacji średnia różnica BA full minus {METHOD_PL[c['selector']]} wyniosła {number(d['mean'],language)}, skorygowany przybliżony przedział 95\\%: {effect_cell(d,language)}; eksploracyjne p po korekcie Holma: {number(c.get('primary_BA_Holm_p_approx',1.),language,4)}. Przedział obejmujący zero nie dowodzi równoważności.")
        (folder/'primary-findings.tex').write_text('\n\n'.join(texts)+'\n')
        if len(primary)==2:
            by_selector={c['selector']:c for c in primary}
            f=primary[0]['views']['early_all']['full'];v=by_selector['variance']['views']['early_all']['selected'];a=by_selector['anova']['views']['early_all']['selected']
            if language=='en':
                abstract=(f"Full-feature concatenation achieved mean BA {number(f['balanced_accuracy']['mean'])} and AUROC {number(f['auroc']['mean'])}; variance filtering yielded {number(v['balanced_accuracy']['mean'])}/{number(v['auroc']['mean'])}, and ANOVA {number(a['balanced_accuracy']['mean'])}/{number(a['auroc']['mean'])}. "
                    f"Approximate corrected intervals did not establish predictive superiority or equivalence. Comparable cumulative four-view workflow times were {number(by_selector['variance']['comparable_operation_speed_ratio_full_over_selected'],digits=1)} and {number(by_selector['anova']['comparable_operation_speed_ratio_full_over_selected'],digits=1)} times lower with filtering. "
                    f"Primary fold-process peak RSS was {number(primary[0]['full_peak_RSS_bytes']/2**30,digits=2)} GiB for full inputs and approximately {number(max(c['selected_peak_RSS_bytes'] for c in primary)/2**30,digits=2)} GiB after selection. "
                    "Full-feature learning was feasible; preselection substantially reduced cost, with small point differences and unresolved predictive uncertainty.")
            else:
                abstract=(f"Konkatenacja full: BA {number(f['balanced_accuracy']['mean'],language)}, AUROC {number(f['auroc']['mean'],language)}; wariancja: {number(v['balanced_accuracy']['mean'],language)}/{number(v['auroc']['mean'],language)}, ANOVA: {number(a['balanced_accuracy']['mean'],language)}/{number(a['auroc']['mean'],language)}. "
                    "Nie wykazano ani przewagi predykcyjnej full, ani równoważności wariantów. Preselekcja wyraźnie zmniejszyła koszt.")
            (folder/'abstract-results.tex').write_text(abstract+'\n')

        verifications=[]
        for c in cases:
            v=c['verification']
            if v:verifications.append(c['protocol']+' / '+c['selector']+f" / k={c['k']}: {v['folds']} folds, {v['models_replayed']} models; max score error {v['max_score_error']:.2e}, max relative gap {v['max_relative_gap']:.2e}.")
        (folder/'verification.tex').write_text('\n\n'.join(verifications)+'\n')
    if primary:
        target = Path('manuscript/generated/figures')
        target.mkdir(parents=True, exist_ok=True)
        figures(cases, target)
    print(json.dumps({'status':summary['status'],'new_fits':summary['new_CPL_fits'],'cases':len(cases)},indent=2))

if __name__=='__main__':main()
