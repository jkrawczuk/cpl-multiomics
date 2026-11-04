"""Aggregate full-QC single-CPL results and rebuild editable report inputs."""
import argparse
from datetime import datetime,timezone
import json
import os
os.environ.setdefault("MPLCONFIGDIR","/private/tmp/cpl-matplotlib")
from pathlib import Path
import numpy as np
from pb.multiomics.artifacts.io import save_json
from ..analysis.single import summarize
from .labels import view_label

RUNS=('single-full-main','single-full-permutation','single-full-site')


def fmt(x,n=3):return f'{x:.{n}f}'.replace('.',',')



def table(summary,path):
    lines=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{lrrrr}\toprule',
           r'Model & BA & ACC & F1 & AUROC\\\midrule']
    for row in summary['metrics']:
        cells=[f"${fmt(row[k]['mean'])}\\pm{fmt(row[k]['sd'])}$" for k in ('balanced_accuracy','accuracy','f1','auroc')]
        lines.append(row.get('label',view_label(row['method'],'pl'))+' & '+' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',
        r'\caption{'+summary['name'].replace('_',r'\_')+f": {summary['completed_folds']}/{summary['expected_folds']} podziałów; średnia $\\pm$ SD między foldami. SD nie jest przedziałem ufności."+r'}\end{table}'])
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    root=Path('results');generated=Path('report/generated');generated.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for name in RUNS:
        directory=root/name
        if not (directory/'config.json').exists():continue
        s=summarize(directory)
        if 'base_CPL_fits' not in s:raise ValueError('This narrative template requires CPL results')
        for row in s['metrics']:row['label']=view_label(row['method'],'pl')
        save_json(directory/'summary.json',s)
        summaries.append(s)
        if s['completed_folds']:table(s,generated/f'{name}.tex')
    if args.require_complete:
        if len(summaries)!=len(RUNS) or not all(s['complete'] and s['verification'] and s['verification']['status']=='passed' for s in summaries):
            raise ValueError('Planned runs are incomplete or unverified')
    completed=all(s['complete'] and s['verification'] and s['verification']['status']=='passed' for s in summaries) and len(summaries)==len(RUNS)
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),'status':'complete_verified' if completed else 'in_progress',
             'runs':summaries,'CPL_fits':sum(s['base_CPL_fits'] for s in summaries),
             'total_verified_models':sum(s['verification']['models_replayed'] for s in summaries if s['verification']),
             'maximum_fold_process_RSS_bytes':max((s['process_peak_rss_bytes_max'] for s in summaries),default=0)}
    first_environment=Path('results/single-full-main/environment.json')
    if completed and first_environment.exists():
        start=datetime.fromisoformat(json.loads(first_environment.read_text())['started_utc'])
        finished=max(datetime.fromisoformat(s['verification']['finished_utc']) for s in summaries)
        summary['elapsed_wall_through_all_verification_seconds']=(finished-start).total_seconds()
    summary['phase_wall_seconds_sum']=sum(r['sum_wall_seconds'] for s in summaries for r in s['phase_timings'])
    summary['phase_CPU_seconds_sum']=sum(r['sum_cpu_seconds'] for s in summaries for r in s['phase_timings'])
    summary['verification_seconds_sum']=sum(s['verification']['wall_seconds'] for s in summaries if s['verification'])
    save_json('docs/single-stage-summary.json',summary)
    lines=[]
    if not completed:lines.append(r'\textbf{Obliczenia lub ich niezależna weryfikacja trwają. Poniższe zestawienia mają charakter częściowy.}')
    main_summary=next((s for s in summaries if s['name']=='single-full-main'),None)
    if main_summary and main_summary['completed_folds']:
        lines.append(r'\subsection{Główna zagnieżdżona CV}\input{generated/single-full-main.tex}\FloatBarrier')
        rows={r['method']:r for r in main_summary['metrics']}
        contrasts=main_summary['contrasts']
        narrative=[]
        for c in contrasts:
            if c['reference']=='best_single':
                narrative.append(f"{view_label(c['candidate'],'pl')}: średnia sparowana różnica BA względem omiki wybranej w treningu wynosi {fmt(c['mean_delta_BA'])} ({c['wins']} popraw, {c['ties']} remisów, {c['losses']} pogorszeń).")
        lines.append('\n\n'.join(narrative))
        lines.append(r'\begin{table}[htbp]\centering\small\begin{tabular}{l'+'r'*main_summary['outer_repeats']+r'}\toprule Model & '+' & '.join(f'Powt. {repeat+1} BA/AUROC' for repeat in range(main_summary['outer_repeats']))+r'\\\midrule')
        for row in main_summary['metrics']:
            values=[]
            for repeat in range(main_summary['outer_repeats']):
                match=next((x for x in row['pooled_oof'] if x['repeat']==repeat and x['patients']==main_summary['patients']),None)
                values.append(fmt(match['balanced_accuracy'])+'/'+fmt(match['auroc']) if match else '---')
            lines.append(row.get('label',view_label(row['method'],'pl'))+' & '+' & '.join(values)+r' \\')
        lines.append(r'\bottomrule\end{tabular}\caption{Metryki policzone łącznie z '+str(main_summary['patients'])+r' predykcji OOF w każdym kompletnym powtórzeniu. AUROC łączone między foldami jest pomocnicze, bo modele i skale wyników mogą się różnić.}\end{table}')
        lines.append(r'\begin{table}[htbp]\centering\small\begin{tabular}{l'+'r'*len(main_summary['C_grid'])+r'}\toprule Model & '+' & '.join(f'$C={C:g}$' for C in main_summary['C_grid'])+r'\\\midrule')
        for view in main_summary['views']:
            counts=rows[view]['selected_C_counts']
            lines.append(view_label(view,'pl')+' & '+' & '.join(str(counts.get(str(C),0)) for C in main_summary['C_grid'])+r' \\')
        lines.append(r'\bottomrule\end{tabular}\caption{Wybór $C$ wyłącznie z wewnętrznej BA; liczba zewnętrznych foldów.}\end{table}')
        best_counts=rows['best_single']['selected_modality_counts']
        lines.append('Omika wybrana w treningu: '+', '.join(f'{view_label(m,'pl')} {best_counts.get(m,0)} razy' for m in main_summary['modalities'])+'.')
        best_BA=max(main_summary['metrics'],key=lambda r:r['balanced_accuracy']['mean'])
        best_AUC=max(main_summary['metrics'],key=lambda r:r['auroc']['mean'])
        lines.append(f"Najwyższą średnią BA w tej tabeli ma {best_BA['label']} ({fmt(best_BA['balanced_accuracy']['mean'])}), a najwyższe średnie AUROC {best_AUC['label']} ({fmt(best_AUC['auroc']['mean'])}). Jest to opis wyników, bez stwierdzenia istotności różnic.")
        lines.append(f"Klasyfikacja integratora uczonego z OOF pokryła się z klasyfikacją pojedynczej omiki wybranej w treningu w {main_summary['learned_equals_best_single_prediction_folds']}/{main_summary['completed_folds']} foldach. AUROC binarnych głosów i surowego CPL nadal może się różnić.")

        if main_summary['vote_weights_mean_normalized']:
            lines.append('Średnie znormalizowane wagi późnej integracji OOF ('+', '.join(view_label(m,'pl').lower() if m=='methylation' else view_label(m,'pl') for m in main_summary['modalities'])+'): '+', '.join(fmt(w) for w in main_summary['vote_weights_mean_normalized'])+'. Wagi opisują integrator, nie biologiczną ważność omik.')
            lines.append('Liczba dodatnich wag omik w LP integratora (próg opisowy $10^{-8}$): '+', '.join(f"{k} omik w {v} foldach" for k,v in sorted(main_summary['vote_active_modalities_histogram'].items()))+'. LP może wybrać pojedynczą omikę; nie wymusza połączenia wszystkich '+('trzech' if len(main_summary['modalities'])==3 else str(len(main_summary['modalities'])))+'.')
    for name,title in [('single-full-permutation','Kontrola permutacyjna'),('single-full-site','Podział według źródła próbek')]:
        s=next((s for s in summaries if s['name']==name),None)
        if s and s['completed_folds']:
            lines.append('\\subsection{'+title+'}\\input{generated/'+name+'.tex}\\FloatBarrier')
            lines.append('Liczby pacjentów w testach: '+', '.join(str(n) for n in s['outer_test_sizes'])+'.')
            if name=='single-full-permutation':
                values=[r['balanced_accuracy']['mean'] for r in s['metrics']]
                lines.append(f"Średnia BA w tej kontroli wynosiła od {fmt(min(values))} do {fmt(max(values))}. Integrator miał wszystkie wagi zerowe w {s['learned_zero_weight_fallback_folds']}/{s['completed_folds']} foldach, co uruchomiło uprzednio ustalony fallback do większości.")
                constant=', '.join(f"{view_label(m,'pl')}: {s['constant_final_models'].get(m,0)}" for m in s['views'])
                lines.append('Liczba końcowych modeli z zerowym wektorem wag: '+constant+'. Stały klasyfikator ma BA i AUROC 0,5. Przy przewidywaniu zawsze G3 i udziale tej klasy około 52\\% jego F1 wynosi około 0,68; przy przewidywaniu zawsze G2 F1 dla G3 wynosi 0. F1 nie ma uniwersalnego poziomu losowego 0,5. Nie są to nieudane dopasowania: certyfikat dotyczy również takiego optimum.')
            if name=='single-full-site':
                lines.append(r'\begin{table}[htbp]\centering\small\begin{tabular}{lrr}\toprule Model & Łączna BA OOF & Łączne AUROC OOF\\\midrule')
                for row in s['metrics']:
                    pooled=next((v for v in row['pooled_oof'] if v['patients']==s['patients']),None)
                    if pooled:lines.append(row.get('label',view_label(row['method'],'pl'))+' & '+fmt(pooled['balanced_accuracy'])+' & '+fmt(pooled['auroc'])+r' \\')
                lines.append(r'\bottomrule\end{tabular}\caption{Podział site: metryki ze wszystkich '+str(s['patients'])+r' predykcji OOF. To dodatkowy sposób agregacji tych samych testów, nie nowa niezależna próba. AUROC łączone między modelami ma ograniczenie różnych skal.}\end{table}\FloatBarrier')

    (generated/'single-results.tex').write_text('\n\n'.join(lines)+'\n')
    time_lines=[]
    if completed:
        time_lines.append(f"Od startu głównego przebiegu do końca niezależnej weryfikacji wszystkich protokołów upłynęło {fmt(summary['elapsed_wall_through_all_verification_seconds'],1)} s. Suma zmierzonych czasów CPU etapów: {fmt(summary['phase_CPU_seconds_sum'],1)} s; niezależny replay: {fmt(summary['verification_seconds_sum'],1)} s czasu ściennego. Budowa PDF następuje później.")
    if main_summary and main_summary['completed_folds']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figures=Path('report/figures');figures.mkdir(exist_ok=True)
        data=main_summary['metrics'];positions=np.arange(len(data))
        fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
        for ax,key,title in zip(axes,('balanced_accuracy','auroc'),('Balanced accuracy','AUROC')):
            ax.errorbar([r[key]['mean'] for r in data],positions,
                        xerr=[r[key]['sd'] for r in data],fmt='o',capsize=3,color='#215c92')
            ax.set_xlabel(title);ax.set_xlim(.4,1.);ax.grid(axis='x',alpha=.25)
            ax.set_yticks(positions,labels=[r['label'] for r in data])
        axes[0].invert_yaxis()
        fig.suptitle(f"Pełne omiki, pojedyncze CPL: {main_summary['completed_folds']}/{main_summary['expected_folds']} foldów")
        fig.tight_layout();fig.savefig(figures/'single-quality.pdf');plt.close(fig)
        results_path=generated/'single-results.tex'
        text=results_path.read_text()
        figure='\n'+r'\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{figures/single-quality.pdf}\caption{Główna CV: średnie BA i AUROC oraz SD między foldami. Odcinki nie są przedziałami ufności.}\end{figure}\FloatBarrier'+'\n'
        anchor=r'\subsection{Kontrola permutacyjna}'
        text=text.replace(anchor,figure+anchor,1) if anchor in text else text+figure
        results_path.write_text(text)
    phase_labels={'preprocessing':'Skalowanie i zapis parametrów','CPL_fit':'Uczenie CPL','prediction':'Predykcje bazowe',
        'certificate_check':'Niezależna kontrola certyfikatów','model_serialization':'Zapis modeli',
        'prediction_serialization':'Zapis predykcji bazowych','aggregation_weight_fit':'Uczenie wag OOF',
        'aggregation_prediction':'Agregacja testowa'}
    for s in summaries:
        if not s['completed_folds']:continue
        time_lines.extend(['\\subsection{'+s['name']+'}',
            f"Ukończone foldy: {s['completed_folds']}/{s['expected_folds']}; dopasowania CPL: {s['base_CPL_fits']}. "
            f"Suma czasów foldów wynosi {fmt(s['fold_wall_seconds_sum'],1)} s. "
            f"Zmierzony czas ścienny zakończonych wywołań wykonawcy: {fmt(s['invocation_wall_seconds_sum'],1)} s. "
            f"Szczytowy RSS pojedynczego procesu foldu: {fmt(s['process_peak_rss_bytes_max']/2**30,2)} GiB "
            f"(mediana szczytów {fmt(s['process_peak_rss_bytes_median']/2**30,2)} GiB).",
            r'\begin{table}[htbp]\centering\small\begin{tabular}{lrrr}\toprule Etap & Wywołania & Suma wall [s] & Suma CPU [s]\\\midrule'])
        for r in s['phase_timings']:
            time_lines.append(phase_labels.get(r['phase'],r['phase'])+f" & {r['calls']} & {fmt(r['sum_wall_seconds'],6 if r['sum_wall_seconds']<.01 else 2)} & {fmt(r['sum_cpu_seconds'],6 if r['sum_cpu_seconds']<.01 else 2)}"+r' \\')
        time_lines.append('Pozostała obsługa CV'+f" & {s['completed_folds']} & {fmt(s['unattributed_fold_wall_seconds'],2)} & ---"+r' \\')
        time_lines.append(r'\bottomrule\end{tabular}\caption{Czasy sumowane po procesach; praca dwóch procesów nakłada się w czasie. Pozostała obsługa to różnica czasu foldów i sumy mierzonych etapów, m.in. wybór parametrów, metryki, GC i obsługa dzienników.}\end{table}')
        time_lines.append(r'\begin{table}[htbp]\centering\small\begin{tabular}{llrrrr}\toprule Model & Trening & Liczba & Suma [s] & Średnia [s] & Maks. [s]\\\midrule')
        for r in s['CPL_fit_timings']:
            time_lines.append(f"{view_label(r['view'],'pl')} & "+('wewnętrzny' if r['stage']=='inner' else 'końcowy')+f" & {r['calls']} & {fmt(r['sum_seconds'],1)} & {fmt(r['mean_seconds'],2)} & {fmt(r['max_seconds'],2)}"+r' \\')
        time_lines.append(r'\bottomrule\end{tabular}\caption{Samo uczenie CPL, osobno dla omik i konkatenacji.}\end{table}\FloatBarrier')
        time_lines.append(r'\begin{table}[htbp]\centering\small\begin{tabular}{r'+'r'*len(s['views'])+r'}\toprule $C$ & '+' & '.join(('Wszystkie' if view=='early_all' else view_label(view,'pl'))+' [s]' for view in s['views'])+r'\\\midrule')
        for C in s['C_grid']:
            values=[next((r for r in s['CPL_inner_timings_by_C'] if r['C']==C and r['view']==view),None)
                    for view in s['views']]
            time_lines.append(fmt(C,0)+' & '+' & '.join(fmt(r['mean_seconds'],2) if r else '---' for r in values)+r' \\')
        time_lines.append(r'\bottomrule\end{tabular}\caption{Średni czas pojedynczego wewnętrznego dopasowania CPL według $C$. Surowe liczniki i maksima zapisano w agregatach JSON.}\end{table}\FloatBarrier')

    (generated/'single-timing.tex').write_text('\n\n'.join(time_lines)+'\n')
    verification=[]
    for s in summaries:
        v=s['verification']
        if v:verification.append(f"{s['name']}: zweryfikowano {v['verified_folds']} foldów i {v['models_replayed']} modeli; maksymalny błąd odtworzenia wyniku liniowego {v['max_score_error']:.2e}, maksymalna względna luka {v['max_relative_gap']:.2e}; czas replay {fmt(v['wall_seconds'],1)} s.")
    (generated/'single-verification.tex').write_text('\n\n'.join(verification)+'\n')
    print(json.dumps({'status':summary['status'],'folds':{s['name']:s['completed_folds'] for s in summaries},'CPL_fits':summary['CPL_fits']},indent=2))

if __name__=='__main__':main()
