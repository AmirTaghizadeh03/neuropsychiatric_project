# neuropsychiatric_project
# Author = Amir Taghizadeh


# imports

import os
import pandas as pd
import re
import scanpy as sc
import numpy as np
from scipy.stats import ttest_ind
import gseapy as gp
import io

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn2

from sklearn.metrics import roc_curve, auc

# step 0: directories
base_dir = r"C:\Users\Asus\Desktop\projects\neuropsychiatric_project"
raw_dir = os.path.join(base_dir, 'data', 'raw')
processed_dir = os.path.join(base_dir, 'data', 'processed')
results_dir = os.path.join(base_dir, 'results')
figures_dir = os.path.join(base_dir, 'figures')

# step 1: loading df

df_path = os.path.join(raw_dir, 'GSE53987_series_matrix.txt')
df = pd.read_csv(df_path, sep='\t', comment='!', index_col=0)
df = df.drop_duplicates()
df = df.dropna()


print(df.shape, df.columns)



# step 2: extracting metadata

meta_lines = []
with open(df_path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        if line.startswith('!Sample_characteristics_ch1'):
            meta_lines.append(line.strip('\n'))

disease_lines = [line for line in meta_lines if 'disease state' in line.lower()][0]
statuses = re.findall('"(.*?)"', disease_lines)

disease_labels = [
    'BP' if 'bipolar disorder' in s.lower()
    else 'MDD' if 'major depressive disorder' in s.lower()
    else 'SD' if 'schizophrenia' in s.lower()
    else 'Control' 
    for s in statuses
]
df_columns = disease_labels

print(pd.Series(disease_labels).value_counts())


# step 3: anndata object

adata = sc.AnnData(df.T)
adata.var_names_make_unique()
adata.obs['disease state'] = disease_labels
sc.pp.calculate_qc_metrics(adata, inplace=True)


# step 4: normalisation

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.write(os.path.join(processed_dir, 'first_anndata.h5ad'))

adata.raw = adata.copy()

# step 5: DEA


exp = pd.DataFrame(adata.raw.X, index=adata.obs_names, columns=adata.raw.var_names)
exp['disease state'] = adata.obs['disease state'].values
print(exp.shape)
bp_exp = exp[exp['disease state'] == 'BP'].drop('disease state', axis=1)
sd_exp = exp[exp['disease state'] == 'SD'].drop('disease state', axis=1)
mdd_exp = exp[exp['disease state'] == 'MDD'].drop('disease state', axis=1)
ctrl_exp = exp[exp['disease state'] == 'Control'].drop('disease state', axis=1)

bp_results = []

for gene in exp.columns[:-1]:
        t_stat, p_value = ttest_ind(bp_exp[gene], ctrl_exp[gene], equal_var=False)
        logFC = np.log2(bp_exp[gene].mean() + 1e-9) - np.log2(ctrl_exp[gene].mean() + 1e-9)
        bp_results.append((gene, logFC, p_value))

bp_deg_df = pd.DataFrame(bp_results, columns=['Gene', 'log2FC', 'pval'])
bp_deg_df['adj_pval'] = bp_deg_df['pval'] * len(bp_deg_df) / (np.arange(1, len(bp_deg_df) + 1))
bp_deg_df.sort_values('pval', inplace=True)

print(bp_deg_df.shape, bp_deg_df.head(5))
bp_deg_df_path = os.path.join(results_dir, 'DEG_BP_vs_Control,csv')
bp_deg_df.to_csv(bp_deg_df_path, index=False)

sd_results = []

for gene in exp.columns[:-1]:
        t_stat, p_value = ttest_ind(sd_exp[gene], ctrl_exp[gene], equal_var=False)
        logFC = np.log2(sd_exp[gene].mean() + 1e-9) - np.log2(ctrl_exp[gene].mean() + 1e-9)
        sd_results.append((gene, logFC, p_value))

sd_deg_df = pd.DataFrame(sd_results, columns=['Gene', 'log2FC', 'pval'])
sd_deg_df['adj_pval'] = sd_deg_df['pval'] * len(sd_deg_df) / (np.arange(1, len(sd_deg_df) + 1))
sd_deg_df.sort_values('pval', inplace=True)

print(sd_deg_df.shape, sd_deg_df.head(5))
sd_deg_df_path = os.path.join(results_dir, 'DEG_SD_vs_Control,csv')
sd_deg_df.to_csv(sd_deg_df_path, index=False)

mdd_results = []

for gene in exp.columns[:-1]:
        t_stat, p_value = ttest_ind(mdd_exp[gene], ctrl_exp[gene], equal_var=False)
        logFC = np.log2(mdd_exp[gene].mean() + 1e-9) - np.log2(ctrl_exp[gene].mean() + 1e-9)
        mdd_results.append((gene, logFC, p_value))

mdd_deg_df = pd.DataFrame(mdd_results, columns=['Gene', 'log2FC', 'pval'])
mdd_deg_df['adj_pval'] = bp_deg_df['pval'] * len(mdd_deg_df) / (np.arange(1, len(mdd_deg_df) + 1))
mdd_deg_df.sort_values('pval', inplace=True)

print(mdd_deg_df.shape, mdd_deg_df.head(5))
mdd_deg_df_path = os.path.join(results_dir, 'DEG_MDD_vs_Control,csv')
mdd_deg_df.to_csv(mdd_deg_df_path, index=False)


# step 6: Annotation

annot_file = os.path.join(raw_dir, 'GPL570.annot')

table_lines = []
with open(annot_file, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        split_lines = line.strip().split('\t')
        if len(split_lines) > 1:
            table_lines.append(split_lines)

header = table_lines[0]
data = table_lines[1:]
annot_file = pd.DataFrame(data, columns=header)


prob_col = [c for c in annot_file.columns if 'id' in c.lower()][0]
symbol_col = [c for c in annot_file.columns if 'gene symbol' in c.lower()][0]

annot_file = annot_file[[prob_col ,symbol_col]].rename(columns={prob_col: 'ID', symbol_col: 'Gene symbol'})
print(annot_file.columns)

annot_file['Gene symbol'] = annot_file['Gene symbol'].replace('', pd.NA).fillna(annot_file['ID'])

bp_deg_annot = bp_deg_df.merge(annot_file[['ID', 'Gene symbol']], left_on='Gene', right_on='ID', how='left')
bp_deg_annot = bp_deg_annot.drop(columns=['ID'])
bp_deg_annot['Gene symbol'] = bp_deg_annot['Gene symbol'].fillna(bp_deg_annot['Gene'])
bp_deg_annot_path = os.path.join(results_dir, 'bp_deg_annotation.csv')
bp_deg_annot.to_csv(bp_deg_annot_path, index=False)

sd_deg_annot = sd_deg_df.merge(annot_file[['ID', 'Gene symbol']], left_on='Gene', right_on='ID', how='left')
sd_deg_annot = sd_deg_annot.drop(columns=['ID'])
sd_deg_annot['Gene symbol'] = sd_deg_annot['Gene symbol'].fillna(sd_deg_annot['Gene'])
sd_deg_annot_path = os.path.join(results_dir, 'sd_deg_annotation.csv')
sd_deg_annot.to_csv(sd_deg_annot_path, index=False)

mdd_deg_annot = mdd_deg_df.merge(annot_file[['ID', 'Gene symbol']], left_on='Gene', right_on='ID', how='left')
mdd_deg_annot = mdd_deg_annot.drop(columns=['ID'])
mdd_deg_annot['Gene symbol'] = mdd_deg_annot['Gene symbol'].fillna(mdd_deg_annot['Gene'])
mdd_deg_annot_path = os.path.join(results_dir, 'mdd_deg_annotation.csv')
mdd_deg_annot.to_csv(mdd_deg_annot_path, index=False)


# step 7: enrichment pathaway

sd_top200_degs = sd_deg_annot['Gene symbol'].head(200).tolist()

path_dir = os.path.join(results_dir, 'pathaway')
os.makedirs(path_dir, exist_ok=True)
enrichr_libs = [
    "GO_Biological_Process_2021",
    "KEGG_2021_Human"
]
    
for l in enrichr_libs:
    gp.enrichr(
        gene_list=sd_top200_degs,
        gene_sets=l,
        outdir=path_dir,
        no_plot=True,
        cutoff=0.05
    )
    

# step 8: annot for ml

expr_path = df_path
expr_df = pd.read_csv(expr_path, sep='\t', comment='!', header=0, dtype=str)
expr_df = expr_df.rename(columns={expr_df.columns[0]: 'ID'})
expr_df['ID'] = expr_df['ID'].str.strip()

print(expr_df.head(5))
annot_file = os.path.join(raw_dir, 'GPL570.annot')

table_lines = []
with open((annot_file), 'r', encoding='latin1') as f:
    lines = f.readlines()
for i, line in enumerate(lines):
    if line.startswith('!platform_table_begin'):
        table_start = i + 1
        break
table_str = ''.join(lines[table_start:])
annot = pd.read_csv(io.StringIO(table_str), sep='\t', dtype=str)

annot['ID'] = annot['ID'].str.strip()
annot['Gene symbol'] = annot['Gene symbol'].str.strip()

annot = annot[annot['Gene symbol'].notna() & (annot['Gene symbol'] != '')]
print(annot.shape, annot.columns)
merged_df = pd.merge(expr_df, annot[['ID','Gene symbol']], on='ID', how='inner')
sample_cols = merged_df.columns.difference(['ID', 'Gene symbol'])
merged_df[sample_cols] = merged_df[sample_cols].apply(pd.to_numeric, errors='coerce')
merged_agg = merged_df.groupby('Gene symbol')[sample_cols].mean()
print(merged_agg.head(5))


# step 9: creating new AnnData for ml

adata_sc = sc.AnnData(merged_agg.T)
adata_sc.obs['disease state'] = disease_labels
adata_sc.var_names_make_unique()

adata_schizo = adata_sc[adata_sc.obs['disease state'].isin(['SD' , 'Control'])].copy()
print(adata_schizo)
adata_schizo.obs['disease state'].value_counts()

adata_schizo.write(os.path.join(processed_dir, 'final_anndata.h5ad'))

# step 10: gene based rf and lr

X = adata_schizo.X
y = adata_schizo.obs['disease state'].map({'SD': 0, 'Control': 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_y_pred = rf.predict(X_test)

rf_class_report = classification_report(y_test, rf_y_pred)
rf_roc_auc_score = roc_auc_score(y_test, rf_y_pred)

print(rf_class_report)
print(rf_roc_auc_score)

rf_results = os.path.join(results_dir, 'RF_results.csv')

with open(rf_results, 'w') as f:
    f.write('\nclassification_report\n')
    f.write(f'\n{rf_class_report}\n')
    f.write('\nroc_auc_score\n')
    f.write(f'\n{rf_roc_auc_score}\n')

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_y_pred = lr.predict(X_test)

lr_class_report = classification_report(y_test, lr_y_pred)
lr_roc_auc_score = roc_auc_score(y_test, lr_y_pred)

print(lr_class_report)
print(lr_roc_auc_score)

lr_results = os.path.join(results_dir, 'LR_results.csv')

with open(lr_results, 'w') as f:
    f.write('\nclassification_report\n')
    f.write(f'\n{lr_class_report}\n')
    f.write('\nroc_auc_score\n')
    f.write(f'\n{lr_roc_auc_score}\n')

# step 11: feature importance

feature_importance_rf = pd.DataFrame(
    {'Gene': adata_schizo.var_names, 'importance': rf.feature_importances_}
                                 ).sort_values('importance', ascending=False)
coefficients = lr.coef_[0]
importance = abs(coefficients)
feature_importance_lr = pd.DataFrame(
    {'Gene': adata_schizo.var_names, 'importance': importance, 'effect': coefficients}
                                 ).sort_values('importance', ascending=False)

feature_importance_rf.head(100).to_csv(os.path.join(results_dir, 'SD_RF_top_genes.csv'), index=False)
feature_importance_lr.head(100).to_csv(os.path.join(results_dir, 'SD_LR_top_genes.csv'), index=False)

rf_top100 = feature_importance_rf.head(100)
lr_top100 = feature_importance_lr.head(100)
combined_top100 = pd.concat([
    rf_top100.assign(Model='RF'),
    lr_top100.assign(Model='LR')
])
combined_top100.to_csv(os.path.join(results_dir, 'SD_combined_top_genes.csv'), index=False)

overlap = set(rf_top100['Gene']).intersection(set(lr_top100['Gene']))
overlap_df = pd.DataFrame(list(overlap), columns=['Gene'])
overlap_df.to_csv(os.path.join(results_dir, 'model_genes_overlape.csv'), index=False)

print("Overlap count:", len(overlap))
print("Overlap genes:", overlap)

deg_overlap_genes = ['APOD', 'PFN2', 'ADM', 'MT3']  

deg_check = sd_deg_annot[sd_deg_annot['Gene symbol'].isin(deg_overlap_genes)]
model_deg_overlap = deg_check.to_csv(
    os.path.join(results_dir, 'model_deg_genes_overlap.csv'), index=False)


print(deg_check)


# step 12: pahtaway enrichment of overlap genes

overlap_path = deg_check['Gene symbol'].head(2).tolist()

path_directory = os.path.join(results_dir, 'overlap_path')
os.makedirs(path_directory, exist_ok=True)

gp.enrichr(
    gene_list=overlap_path,
    gene_sets= "GO_Biological_Process_2021",
    outdir=path_directory,
    no_plot=True,
    cutoff=0.05
    )

# step 13: CV

scores_rf = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
scores_lr = cross_val_score(lr, X, y, cv=5, scoring='roc_auc')

cv_rf = scores_rf.mean()
cv_lr = scores_lr.mean()

print(cv_rf)
print(cv_lr)
cross_valid = os.path.join(results_dir, 'cv_models.txt')
with open(cross_valid, 'w') as f:
    f.write('\nRF Cross Validation\n')
    f.write(f'\n{cv_rf}\n')
    f.write('\nLR Cross Validation\n')
    f.write(f'\n{cv_lr}\n')


# step 14: visualisation

## PCA & UMAP
adata_cluster = adata.copy()
sc.pp.calculate_qc_metrics(adata_cluster, inplace=True)
sc.pp.scale(adata_cluster, max_value=10)

sc.tl.pca(adata_cluster, svd_solver='arpack')
plt.figure(figsize=(6,5))
sc.pl.pca(adata_cluster, color='total_counts', show=False)
pca_file = os.path.join(figures_dir, 'PCA_neuropsychiatric.png')
plt.savefig(pca_file, dpi=300, bbox_inches='tight')

print('Done creating pca image.')

sc.pp.neighbors(adata_cluster, n_neighbors=10, n_pcs=40)
sc.tl.leiden(adata_cluster, resolution=0.5)

sc.tl.umap(adata_cluster)
plt.figure(figsize=(6,5))
sc.pl.umap(adata_cluster, color=['leiden', 'disease state'], show=False)
umap_file = os.path.join(figures_dir, 'UMAP_neuropsychiatric.png')
plt.savefig(umap_file, dpi=300, bbox_inches='tight')

print('Done creating umap image.')


## SD DEG Volcano Plot

plt.figure(figsize=(8,6))
sns.scatterplot(
    data=sd_deg_annot,
    x='log2FC',
    y=-np.log10(sd_deg_annot['pval']),
    hue=sd_deg_annot['adj_pval'] < 0.05,
    palette={True: 'red', False: 'gray'},
    alpha=0.7
    )

plt.axvline(0, color="black", lw=1)
plt.xlabel("log2 Fold Change (SD vs Control)")
plt.ylabel("-log10(p-value)")
plt.title("Volcano Plot: Schizophrenia vs Control")
volcano_path = os.path.join(figures_dir, 'Volcano_SD_deg.png')
plt.savefig(volcano_path, dpi=300, bbox_inches='tight')

print("Done with DEG volcano plot. ")

## SD enrichment barplot

for l in enrichr_libs:
    file_name = f'{l}.human.enrichr.reports.txt'
    file_path = os.path.join(path_dir, file_name)

    path_df = pd.read_csv(file_path, sep='\t', encoding='utf-8')
    keep_cols = [c for c in ['Term', 'Adjusted P-value', 'Overlap', 'P-value', 'Combined Score'] if c in path_df.columns]
    path_df = path_df[keep_cols].sort_values(by=keep_cols[1]).head(50)

    out_file = os.path.join(path_dir, f"top20_{l}_enrichment.csv")
    path_df.to_csv(out_file, index=False)
    

libraries = [
    "GO_Biological_Process_2021",
    "KEGG_2021_Human"
]
for li in libraries:
    top_enr_path = os.path.join(path_dir, f"top20_{li}_enrichment.csv")
    enrich = pd.read_csv(top_enr_path)
    score_col = 'Adjusted P-value' if 'Adjusted P-value' in enrich.columns else 'P-value'
    enrich = enrich.sort_values(by=score_col).head(15)
    enrich['Term'] = enrich['Term'].astype(str)

    plt.figure(figsize=(8, 6))
    plt.barh(enrich['Term'], -enrich[score_col].apply(lambda x: np.log10(x)))
    plt.xlabel('-log10(p-value)')
    plt.ylabel('Enriched Term')
    plt.title(f'Top Enriched Terms: {li}')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    # save figure
    plot_file = os.path.join(figures_dir, f"{li}_barplot.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()

print("Done with enrichment barplot. ")

## models feature importances

rf_top20 = feature_importance_rf.head(20)
lr_top20 = feature_importance_lr.head(20)

plt.figure(figsize=(8,6))
sns.barplot(x='importance', y='Gene', data=rf_top20)
plt.title('Random Forest Top 20 Feature Importance')
plt.xlabel('Importance Score')
plt.ylabel('Gene')
plt.tight_layout()
rf_feature = os.path.join(figures_dir, 'RF_Top20_feature_importance.png')
plt.savefig(rf_feature, dpi=300, bbox_inches='tight')

plt.figure(figsize=(8,6))
sns.barplot(x='importance', y='Gene', data=lr_top20)
plt.title('Logistic Regression Top 20 Feature Importance')
plt.xlabel('Importance Score')
plt.ylabel('Gene')
plt.tight_layout()
lr_feature = os.path.join(figures_dir, 'LR_Top20_feature_importance.png')
plt.savefig(lr_feature, dpi=300, bbox_inches='tight')

print("Done with feature importance visualisation. ")

## RF & LR overlap

rf_top100_genes = set(rf_top100['Gene'])
lr_top100_genes = set(lr_top100['Gene'])

venn_fig_file = os.path.join(figures_dir, "venn_RF_LR.png")
plt.figure(figsize=(6,6))
venn2([rf_top100_genes, lr_top100_genes], set_labels=('RF Top 100', 'LR Top 100'))
plt.title("Overlap Between RF and LR Top 100 Genes")
plt.figtext(0.5, -0.05, 
            "Overlap genes: APOD, PFN2, ADM, MT3",
            wrap=True, horizontalalignment='center', fontsize=10)
plt.tight_layout()
plt.savefig(venn_fig_file, dpi=300, bbox_inches='tight')

print("Done with models overlap visualisation. ")

## models and deg overlap

model_deg_overlap_path = os.path.join(results_dir, 'model_deg_genes_overlap.csv')
model_deg_overlap_df = pd.read_csv(model_deg_overlap_path)

plt.figure(figsize=(6,4))
sns.barplot(x='Gene symbol', y='log2FC', data=model_deg_overlap_df, color='skyblue', edgecolor='black')

plt.axhline(0, color='grey', linestyle='--')  
plt.ylabel('Log2 Fold Change')
plt.title('Top 4 Genes Overlap Significance')
plt.tight_layout()
biomarker_out_logfc = os.path.join(figures_dir, 'final_biomarker_logfc.png')
plt.savefig(biomarker_out_logfc, dpi=300, bbox_inches='tight')


plt.figure(figsize=(6,4))
sns.barplot(x='Gene symbol', y='adj_pval', data=model_deg_overlap_df, color='skyblue', edgecolor='black')

plt.axhline(0, color='grey', linestyle='--')  
plt.ylabel('Log2 Fold Change')
plt.title('Top 4 Genes Overlap Significance')
plt.tight_layout()
biomarker_out_pval = os.path.join(figures_dir, 'final_biomarker_pval.png')
plt.savefig(biomarker_out_pval, dpi=300, bbox_inches='tight')

print("Done with final overlap. ")

## ROC & AUC curve

roc_auc_curve = os.path.join(figures_dir, 'ROC_AUC.png')

y_pred_proba_rf = rf.predict_proba(X_test)[:, 1]
y_pred_proba_lr = lr.predict_proba(X_test)[:, 1]

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
roc_auc_lr = auc(fpr_lr, tpr_lr)

plt.figure(figsize=(6,6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {roc_auc_lr:.3f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_rf:.3f})")
plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.savefig(roc_auc_curve, dpi=300, bbox_inches='tight')

print('Done with ROC & AUC Curve. ')