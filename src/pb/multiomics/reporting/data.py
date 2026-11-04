"""LaTeX tables from a completed feature-QC summary; no data filtering."""
from pathlib import Path
from .labels import view_label


def number(value):
    return f'{value:,}'.replace(',',r'\,')


def write_feature_qc_tables(summary,prior,output_dir=Path("report/generated")):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    units={'mrna':r'$\log_2(\mathrm{norm\_count}+1)$','methylation':'beta','mirna':r'$\log_2(\mathrm{RPM}+1)$'}
    table=[r'\begin{table}[htbp]\centering\small',r'\setlength{\tabcolsep}{4pt}',
           r'\begin{tabular}{lrrrrl}\toprule',
           r'Modalność & Liczba cech & Bez braków & Braki [\%] & Do obliczeń & Jednostka\\\midrule']
    for modality,entry in summary['modalities'].items():
        percent=f"{100*prior['modalities'][modality]['missing_fraction']:.2f}".replace('.',',')
        table.append(f"{view_label(modality,'pl')} & {number(entry['source_features'])} & {number(entry['complete_features'])} & {percent} & \\textbf{{{number(entry['final_features'])}}} & {units.get(modality,entry.get('unit','---'))} \\\\")
    table += [r'\bottomrule\end{tabular}',
              r'\caption{Liczby cech dla '+str(summary['cohort_patients'])+r' pacjentów. Bez braków oznacza pomiar u każdego pacjenta; Braki to odsetek brakujących komórek. Do obliczeń oznacza nową pulę po usunięciu braków, dokładnie stałych cech'+(r' i (dla metylacji) wykluczeń technicznych z tabeli~\ref{tab:methylation-qc}' if 'methylation' in summary['modalities'] else '')+r'. '+('miRNA obejmuje dojrzałe nici. ' if 'mirna' in summary['modalities'] else '')+r'Nie zastosowano rankingu wariancji ani limitu liczby cech.}\label{tab:data-features}',r'\end{table}']
    (output_dir/'data-table.tex').write_text('\n'.join(table)+'\n')
    if 'methylation' not in summary['modalities']:return
    methyl=summary['modalities']['methylation']
    table=[r'\begin{table}[htbp]\centering\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{p{7.6cm}rrr}\toprule',
           r'Kryterium & \shortstack{Oznaczone\\w puli wejściowej} & \shortstack{Dodatkowo\\usunięte} & Pozostało\\\midrule',
           f"Bez braków i cech stałych & --- & --- & {number(methyl['after_completeness_and_constant_filter'])} \\\\"]
    for stage in methyl['technical_stages']:
        label=stage['label'].replace('%',r'\%')
        table.append(f"{label} & {number(stage['matches_in_initial_pool'])} & {number(stage['additional_removed'])} & {number(stage['remaining'])} \\\\")
    table += [r'\midrule',f"\\textbf{{Końcowa pula metylacji}} & & & \\textbf{{{number(methyl['final_features'])}}} \\\\",
              r'\bottomrule\end{tabular}',
              r'\caption{Sekwencja wykluczeń technicznych HM450/hg19. Maski pochodzą z adnotacji Zhou i wsp.\ \citep{zhou2017}. Liczba oznaczonych dotyczy wspólnej puli '+number(methyl['complete_features'])+r' kompletnych cech; dodatkowo usunięte to nowe wykluczenia po wcześniejszych krokach. Maski nakładają się, więc kolumny oznaczonych nie należy sumować.}\label{tab:methylation-qc}',r'\end{table}']
    (output_dir/'methylation-qc-table.tex').write_text('\n'.join(table)+'\n')
