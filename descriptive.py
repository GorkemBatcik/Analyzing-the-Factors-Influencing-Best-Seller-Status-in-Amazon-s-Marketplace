import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#import seaborn as sns

df = pd.read_csv("amazon_products.csv")

df = df.drop(columns=["imgUrl", "productURL", "reviews","asin","listPrice"])
# 5) Mantıksız değerleri temizle
df = df[df["stars"].between(0, 5)]
df = df[df["price"] > 0]
df = df[df["boughtInLastMonth"] >= 0]
df = df.dropna()
df =df.dropna(subset=["title"])
#print(df.shape)
#print(df.columns)
#print(df.info())

n_per_category = 1000
sample_list = []

for cat in df["category_id"].unique():
    
    df_cat = df[df["category_id"] == cat]
    
    # Eğer küçük kategoriyse direkt ekle
    if len(df_cat) <= n_per_category:
        sample_list.append(df_cat)
        continue
    
    # True / False ayır
    df_true = df_cat[df_cat["isBestSeller"] == True]
    df_false = df_cat[df_cat["isBestSeller"] == False]
    
    # Oran hesapla
    ratio_true = len(df_true) / len(df_cat)
    
    n_true = int(n_per_category * ratio_true)
    n_false = n_per_category - n_true
    
    # Sample al
    sample_true = df_true.sample(n=min(n_true, len(df_true)), random_state=42)
    sample_false = df_false.sample(n=min(n_false, len(df_false)), random_state=42)
    
    # Birleştir
    sample_cat = pd.concat([sample_true, sample_false])
    
    sample_list.append(sample_cat)
# Tüm kategorileri birleştir
df_sample = pd.concat(sample_list).reset_index(drop=True)
'''
# --------------------------------------------------
# 5) GRAPH 1: AVG STARS BY CATEGORY
# --------------------------------------------------
avg_stars_by_cat = df_sample.groupby("category_id")["stars"].mean().sort_index()

plt.figure()
avg_stars_by_cat.plot(kind="bar")
plt.title("Average Star Rating by Category")
plt.xlabel("Category ID")
plt.ylabel("Average Stars")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 6) GRAPH 2: BEST SELLER COUNT BY CATEGORY
# --------------------------------------------------
bestseller_count_by_cat = (
    df_sample[df_sample["isBestSeller"] == True]
    .groupby("category_id")
    .size()
    .sort_index()
)

plt.figure()
bestseller_count_by_cat.plot(kind="bar")
plt.title("Number of Best Sellers by Category")
plt.xlabel("Category ID")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 7) GRAPH 3: AVG PRICE BY CATEGORY
# --------------------------------------------------
avg_price_by_cat = df_sample.groupby("category_id")["price"].mean().sort_index()

plt.figure()
avg_price_by_cat.plot(kind="bar")
plt.title("Average Price by Category")
plt.xlabel("Category ID")
plt.ylabel("Average Price")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 8) GRAPH 4: BEST SELLER DISTRIBUTION
# --------------------------------------------------
bestseller_dist = df_sample["isBestSeller"].value_counts()

plt.figure()
bestseller_dist.plot(kind="bar")
plt.title("Best Seller Distribution")
plt.xlabel("Best Seller")
plt.ylabel("Number of Products")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 9) GRAPH 5: AVG PRICE VS BEST SELLER
# --------------------------------------------------
avg_price_bs = df_sample.groupby("isBestSeller")["price"].mean()

plt.figure()
avg_price_bs.plot(kind="bar")
plt.title("Average Price by Best Seller Status")
plt.xlabel("Best Seller")
plt.ylabel("Average Price")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 10) GRAPH 6: AVG STARS VS BEST SELLER
# --------------------------------------------------
avg_stars_bs = df_sample.groupby("isBestSeller")["stars"].mean()

plt.figure()
avg_stars_bs.plot(kind="bar")
plt.title("Average Stars by Best Seller Status")
plt.xlabel("Best Seller")
plt.ylabel("Average Stars")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 11) GRAPH 7: AVG SALES VS BEST SELLER
# --------------------------------------------------
avg_sales_bs = df_sample.groupby("isBestSeller")["boughtInLastMonth"].mean()

plt.figure()
avg_sales_bs.plot(kind="bar")
plt.title("Average Monthly Sales by Best Seller Status")
plt.xlabel("Best Seller")
plt.ylabel("Average Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# RANDOM CATEGORY SEÇ
# --------------------------------------------------
random_cat = df_sample["category_id"].sample(1).iloc[0]

# Sadece o kategoriye ait veriler
df_one_cat = df_sample[df_sample["category_id"] == random_cat]

print("Selected Category ID:", random_cat)
print("Number of products in this category:", len(df_one_cat))

# --------------------------------------------------
# SCATTER PLOT (SADECE BU KATEGORİ)
# --------------------------------------------------

plt.figure()

# Not Best Seller (arka plan)
df_false = df_one_cat[df_one_cat["isBestSeller"] == False]
plt.scatter(
    np.log1p(df_false["price"]),
    df_false["stars"],
    color="red",
    alpha=0.3,
    label="Not Best Seller"
)

# Best Seller (üstte)
df_true = df_one_cat[df_one_cat["isBestSeller"] == True]
plt.scatter(
    np.log1p(df_true["price"]),
    df_true["stars"],
    color="green",
    alpha=0.9,
    label="Best Seller"
)

plt.title(f"Price vs Stars (Category {random_cat})")
plt.xlabel("Log(Price)")
plt.ylabel("Stars")
plt.legend()
plt.tight_layout()
plt.show()


# --------------------------------------------------
# RANDOM CATEGORY SELECTION
# --------------------------------------------------
random_cat = 47
df_one_cat = df_sample[df_sample["category_id"] == random_cat]

print("Selected Category ID:", random_cat)
print("Number of products in this category:", len(df_one_cat))

# --------------------------------------------------
# 7) AVERAGE boughtInLastMonth BY BEST SELLER STATUS
#    (for the selected category only)
# --------------------------------------------------
avg_sales_bs_cat = df_one_cat.groupby("isBestSeller")["boughtInLastMonth"].mean()

plt.figure()
avg_sales_bs_cat.plot(kind="bar")
plt.title(f"Average Monthly Sales by Best Seller Status (Category {random_cat})")
plt.xlabel("Best Seller")
plt.ylabel("Average boughtInLastMonth")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 8) AVERAGE PRICE BY BEST SELLER STATUS
#    (for the selected category only)
# --------------------------------------------------
avg_price_bs_cat = df_one_cat.groupby("isBestSeller")["price"].mean()

plt.figure()
avg_price_bs_cat.plot(kind="bar")
plt.title(f"Average Price by Best Seller Status (Category {random_cat})")
plt.xlabel("Best Seller")
plt.ylabel("Average Price")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 9) AVERAGE STARS BY BEST SELLER STATUS
#    (for the selected category only)
# --------------------------------------------------
avg_stars_bs_cat = df_one_cat.groupby("isBestSeller")["stars"].mean()

plt.figure()
avg_stars_bs_cat.plot(kind="bar")
plt.title(f"Average Stars by Best Seller Status (Category {random_cat})")
plt.xlabel("Best Seller")
plt.ylabel("Average Stars")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
'''