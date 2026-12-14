"""
STEP 2: Loading your real business data with pandas

What this does:
- Reads your menu CSV into a structured table (a "DataFrame")
- Prints it out so you can see pandas actually parsed it correctly
- Shows a couple of basic checks every AI engineer runs before trusting data
"""

import pandas as pd

# Load the CSV into a DataFrame - this is the single most common line
# of code in any AI engineer's data-prep work.
menu = pd.read_csv("restaurant_menu.csv")

# See the whole table
print(menu)

# Quick sanity checks - always inspect data before using it
print("\n--- Basic info ---")
print(f"Number of items: {len(menu)}")
print(f"Categories: {list(menu['category'].unique())}")
print(f"Average price: ${menu['price'].mean():.2f}")
print(f"Most expensive item: {menu.loc[menu['price'].idxmax(), 'item_name']}")