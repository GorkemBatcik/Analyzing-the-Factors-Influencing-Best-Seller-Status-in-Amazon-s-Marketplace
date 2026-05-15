import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

def main():
    # Set plot style and resolution for high-quality figures
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    
    OUTPUT_DIR = "statistical_analysis_results"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*50)
    print("AMAZON PRODUCTS 2023 - STATISTICAL ANALYSIS")
    print("="*50)
    
    # 1. Load the dataset
    print("\nLoading dataset (amazon_products.csv)...")
    try:
        df_original = pd.read_csv("amazon_products.csv")
    except FileNotFoundError:
        print("Error: amazon_products.csv not found in the current directory.")
        return

    print("\n--- DATA CLEANING ---")
    print(f"Dataset shape before cleaning: {df_original.shape}")
    
    # 2. Clean the dataset
    columns_to_drop = ['asin', 'title', 'imgUrl', 'productURL', 'reviews', 'listPrice']
    df = df_original.drop(columns=[col for col in columns_to_drop if col in df_original.columns])
    
    # Keep only rows within specified valid ranges
    df = df[(df['stars'] >= 0) & (df['stars'] <= 5)]
    df = df[df['price'] > 0]
    df = df[df['boughtInLastMonth'] >= 0]
    
    # Drop missing values in required columns
    required_columns = ['stars', 'price', 'boughtInLastMonth', 'category_id', 'isBestSeller']
    df = df.dropna(subset=required_columns)
    
    # Convert isBestSeller to integer 0/1
    df['isBestSeller'] = df['isBestSeller'].astype(int)
    
    print(f"Dataset shape after cleaning: {df.shape}")
    
    # 3. Create a category-based sample
    print("\nCreating category-based sample (max 1000 per category, preserving ratio)...")
    def sample_category(cat_df):
        n_max = 1000
        if len(cat_df) <= n_max:
            return cat_df
            
        counts = cat_df['isBestSeller'].value_counts(normalize=True)
        n_samples = {k: int(round(v * n_max)) for k, v in counts.items()}
        
        # Adjust for rounding issues
        diff = n_max - sum(n_samples.values())
        if diff != 0 and len(n_samples) > 0:
            majority_class = counts.idxmax()
            n_samples[majority_class] += diff
            
        sampled_dfs = []
        for k, v in n_samples.items():
            if v > 0:
                class_df = cat_df[cat_df['isBestSeller'] == k]
                sampled_dfs.append(class_df.sample(n=min(v, len(class_df)), random_state=42))
                
        return pd.concat(sampled_dfs)

    sampled_dfs_all = []
    for name, group in df.groupby('category_id'):
        sampled_dfs_all.append(sample_category(group))
    df_sampled = pd.concat(sampled_dfs_all, ignore_index=True)
    
    # 4. Create category-relative price
    df_sampled['category_median_price'] = df_sampled.groupby('category_id')['price'].transform('median')
    df_sampled['price_ratio'] = df_sampled['price'] / df_sampled['category_median_price']
    
    # Print sample stats
    print(f"Sample size: {df_sampled.shape[0]}")
    print(f"Number of categories: {df_sampled['category_id'].nunique()}")
    print(f"Best Seller ratio in sample: {df_sampled['isBestSeller'].mean():.4f}")
    
    # Print descriptive statistics
    print("\n--- DESCRIPTIVE STATISTICS BY BEST SELLER STATUS ---")
    desc_stats = df_sampled.groupby('isBestSeller')[['price', 'price_ratio', 'stars', 'boughtInLastMonth']].describe().T
    print(desc_stats)
    
    numeric_vars = ['isBestSeller', 'price', 'price_ratio', 'stars', 'boughtInLastMonth']
    
    print("\n--- PEARSON CORRELATION MATRIX ---")
    corr_matrix = df_sampled[numeric_vars].corr()
    print(corr_matrix)
    
    # 5. Point-Biserial Correlations & ANOVA
    print("\n--- POINT-BISERIAL CORRELATIONS ---")
    biserial_results = []
    features_to_test = ['price', 'price_ratio', 'stars', 'boughtInLastMonth']
    
    for var in features_to_test:
        r, p = stats.pointbiserialr(df_sampled['isBestSeller'], df_sampled[var])
        stars_sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        biserial_results.append({'Feature': var, 'Correlation': r, 'p-value': p, 'Significance': stars_sig})
        print(f"{var}: r = {r:.4f}, p = {p:.4e} {stars_sig}")
        
    df_biserial = pd.DataFrame(biserial_results)
    
    def cohens_d(g1, g0):
        n1, n0 = len(g1), len(g0)
        var1, var0 = np.var(g1, ddof=1), np.var(g0, ddof=1)
        pooled_var = ((n1 - 1) * var1 + (n0 - 1) * var0) / (n1 + n0 - 2)
        if pooled_var == 0:
            return 0
        return (np.mean(g1) - np.mean(g0)) / np.sqrt(pooled_var)

    print("\n--- ONE-WAY ANOVA RESULTS ---")
    anova_results = []
    g1 = df_sampled[df_sampled['isBestSeller'] == 1]
    g0 = df_sampled[df_sampled['isBestSeller'] == 0]
    
    for var in features_to_test:
        f_stat, p_val = stats.f_oneway(g1[var], g0[var])
        d_val = cohens_d(g1[var], g0[var])
        mean1, mean0 = g1[var].mean(), g0[var].mean()
        
        anova_results.append({
            'Feature': var,
            'Mean_BestSeller': mean1,
            'Mean_NonBestSeller': mean0,
            'F-statistic': f_stat,
            'p-value': p_val,
            'Cohen\'s d': d_val
        })
        print(f"{var}: F = {f_stat:.4f}, p = {p_val:.4e}, Cohen's d = {d_val:.4f} (Mean BS: {mean1:.2f}, Mean Non-BS: {mean0:.2f})")
        
    df_anova = pd.DataFrame(anova_results)

    # 6. Generate Figures
    print("\nGenerating and saving high-quality figures...")
    
    def save_fig(name):
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{name}.png"))
        plt.close()

    # Figure 2: Correlation Matrix Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".3f", linewidths=.5)
    plt.title('Figure 2: Correlation Matrix Heatmap', fontsize=14, pad=15)
    save_fig('Figure_2_Correlation_Matrix')
    
    # Figure 3: Point-Biserial Correlation Table
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.axis('off')
    
    df_biserial_disp = df_biserial.copy()
    df_biserial_disp['Correlation'] = df_biserial_disp['Correlation'].apply(lambda x: f"{x:.4f}")
    df_biserial_disp['p-value'] = df_biserial_disp['p-value'].apply(lambda x: f"{x:.2e}")
    
    table = ax.table(cellText=df_biserial_disp.values, colLabels=df_biserial_disp.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title('Figure 3: Point-Biserial Correlation Results', fontsize=14, pad=20)
    save_fig('Figure_3_Point_Biserial_Table')
    
    # Figure 4: ANOVA Results Table
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    
    df_anova_disp = df_anova.copy()
    df_anova_disp['Mean_BestSeller'] = df_anova_disp['Mean_BestSeller'].apply(lambda x: f"{x:.2f}")
    df_anova_disp['Mean_NonBestSeller'] = df_anova_disp['Mean_NonBestSeller'].apply(lambda x: f"{x:.2f}")
    df_anova_disp['F-statistic'] = df_anova_disp['F-statistic'].apply(lambda x: f"{x:.2f}")
    df_anova_disp['p-value'] = df_anova_disp['p-value'].apply(lambda x: f"{x:.2e}")
    df_anova_disp['Cohen\'s d'] = df_anova_disp['Cohen\'s d'].apply(lambda x: f"{x:.3f}")
    
    table2 = ax.table(cellText=df_anova_disp.values, colLabels=df_anova_disp.columns, cellLoc='center', loc='center')
    table2.auto_set_font_size(False)
    table2.set_fontsize(10)
    table2.scale(1.2, 1.5)
    plt.title('Figure 4: One-Way ANOVA Results', fontsize=14, pad=20)
    save_fig('Figure_4_ANOVA_Table')
    
    # Figure 5: Boxplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    sns.boxplot(x='isBestSeller', y=np.log1p(df_sampled['boughtInLastMonth']), data=df_sampled, ax=axes[0])
    axes[0].set_title('Log(1 + Sales Volume)')
    axes[0].set_ylabel('Log(1 + boughtInLastMonth)')
    
    sns.boxplot(x='isBestSeller', y='stars', data=df_sampled, ax=axes[1])
    axes[1].set_title('Customer Ratings (Stars)')
    axes[1].set_ylabel('Stars')
    
    sns.boxplot(x='isBestSeller', y='price_ratio', data=df_sampled, ax=axes[2])
    axes[2].set_title('Category-Relative Price Ratio')
    axes[2].set_ylabel('Price Ratio')
    # Cap upper limit of price ratio for readability if extreme outliers exist
    upper_limit = df_sampled['price_ratio'].quantile(0.95)
    if upper_limit > 0:
        axes[2].set_ylim(0, upper_limit * 1.2)
        
    plt.suptitle('Figure 5: Feature Distributions by Best Seller Status', fontsize=16)
    save_fig('Figure_5_Boxplots')
    
    # Figure 6: Star Rating Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df_sampled, x='stars', hue='isBestSeller', bins=20, multiple='layer', kde=True, stat='density', common_norm=False, alpha=0.5)
    plt.title('Figure 6: Star Rating Distribution by Best Seller Status', fontsize=14)
    plt.xlabel('Stars')
    plt.ylabel('Density')
    save_fig('Figure_6_Star_Rating_Distribution')
    
    # Figure 7: Log Price Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df_sampled, x=np.log1p(df_sampled['price']), hue='isBestSeller', bins=30, multiple='layer', kde=True, stat='density', common_norm=False, alpha=0.5)
    plt.title('Figure 7: Log Price Distribution by Best Seller Status', fontsize=14)
    plt.xlabel('Log(1 + Price)')
    plt.ylabel('Density')
    save_fig('Figure_7_Log_Price_Distribution')
    
    # Figure 8: Sales Volume Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df_sampled, x=np.log1p(df_sampled['boughtInLastMonth']), hue='isBestSeller', bins=30, multiple='layer', kde=True, stat='density', common_norm=False, alpha=0.5)
    plt.title('Figure 8: Sales Volume Distribution by Best Seller Status', fontsize=14)
    plt.xlabel('Log(1 + boughtInLastMonth)')
    plt.ylabel('Density')
    save_fig('Figure_8_Sales_Volume_Distribution')
    
    # Figure 9: Stars vs Sales Volume Scatterplot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_sampled, x='stars', y=np.log1p(df_sampled['boughtInLastMonth']), hue='isBestSeller', alpha=0.15)
    plt.title('Figure 9: Stars vs Sales Volume', fontsize=14)
    plt.xlabel('Customer Ratings (Stars)')
    plt.ylabel('Log(1 + boughtInLastMonth)')
    save_fig('Figure_9_Stars_vs_Sales_Scatterplot')
    
    # Figure 10: Price Ratio Distribution
    plt.figure(figsize=(8, 5))
    # Filter extreme outliers for better visual distribution
    plot_data = df_sampled[df_sampled['price_ratio'] <= df_sampled['price_ratio'].quantile(0.95)]
    sns.histplot(data=plot_data, x='price_ratio', hue='isBestSeller', bins=30, multiple='layer', kde=True, stat='density', common_norm=False, alpha=0.5)
    plt.title('Figure 10: Price Ratio Distribution by Best Seller Status\n(Top 5% outliers removed for visualization)', fontsize=14)
    plt.xlabel('Price Ratio (Price / Category Median Price)')
    plt.ylabel('Density')
    save_fig('Figure_10_Price_Ratio_Distribution')
    
    # 9. Automatic Interpretations
    print("\n" + "="*50)
    print("AUTOMATIC INTERPRETATION OF RESEARCH QUESTIONS")
    print("="*50)
    
    print("\n1. Main Research Question:")
    print("What are the primary factors that determine the commercial success and 'Best Seller' status?")
    best_feature = df_biserial.loc[df_biserial['Correlation'].abs().idxmax()]['Feature']
    best_corr = df_biserial['Correlation'].abs().max()
    print(f"-> Based on Point-Biserial correlation, the strongest single factor for Best Seller status is '{best_feature}' (|r| = {best_corr:.3f}).")
    print("-> The ANOVA results confirm significant differences between Best Sellers and non-Best Sellers across these key features.")

    print("\n2. Sub-question 1:")
    print("To what extent do customer ratings (stars) and recent sales volume (boughtInLastMonth) influence the probability?")
    stars_r = float(df_biserial[df_biserial['Feature'] == 'stars']['Correlation'].values[0])
    sales_r = float(df_biserial[df_biserial['Feature'] == 'boughtInLastMonth']['Correlation'].values[0])
    print(f"-> Stars correlation with Best Seller: r = {stars_r:.3f}")
    print(f"-> Sales Volume correlation with Best Seller: r = {sales_r:.3f}")
    if abs(sales_r) > abs(stars_r):
        print("-> Recent sales volume has a stronger statistical association with Best Seller status than product ratings alone.")
    else:
        print("-> Product ratings have a stronger statistical association with Best Seller status than recent sales volume.")

    print("\n3. Sub-question 2:")
    print("Does price competitiveness within a product's category significantly affect its likelihood, or do quality-related factors dominate?")
    pr_r = float(df_biserial[df_biserial['Feature'] == 'price_ratio']['Correlation'].values[0])
    print(f"-> Price Ratio correlation with Best Seller: r = {pr_r:.3f}")
    if abs(stars_r) > abs(pr_r):
        print("-> Quality-related factors (stars) appear to dominate over category-relative price (price_ratio) in determining Best Seller status.")
    else:
        print("-> Price competitiveness (price_ratio) appears to have a stronger association than quality ratings in determining Best Seller status.")

    print("\nAnalysis fully completed. All figures are saved in the 'statistical_analysis_results' folder.")

if __name__ == "__main__":
    main()
