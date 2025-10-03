import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Config ---
data_dir = 'C:/Users/Aina Ajibola/Desktop/New folder'
file_path = os.path.join(data_dir, 'hot5_temperature_baku_1940_2025.csv')

# --- Load the data ---
df = pd.read_csv(file_path)

# Ensure proper datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Filter for summer months (June, July, August) and years 1940-2024
summer = df[(df['Date'].dt.month.isin([6, 7, 8])) & (df['Date'].dt.year.between(1940, 2024))].copy()

# --- Step 1: Apply fixed P90 climatology threshold ---
P90 = 28.72
summer['Exceeds_P90'] = summer['Temperature (°C)'] > P90
summer['Year'] = summer['Date'].dt.year

# --- Step 2: Identify consecutive days above P90 ---
summer['Group'] = (summer['Exceeds_P90'] != summer['Exceeds_P90'].shift()).cumsum()

# Filter only periods above P90
above_p90 = summer[summer['Exceeds_P90']]

# Group by 'Group' to find consecutive stretches
consecutive_events = above_p90.groupby('Group').filter(lambda x: len(x) >= 3)

# --- Step 3: Find the first heatwave day for each year ---
first_heatwave_per_year = consecutive_events.groupby('Year')['Date'].min().reset_index()

# --- Step 4: Plot the first heatwave day across years ---
plt.figure(figsize=(12, 6))

# Plot the first heatwave date as day of year without marker
plt.plot(
    first_heatwave_per_year['Year'],
    first_heatwave_per_year['Date'].dt.dayofyear,
    color='b',  # Line color
    linestyle='-',  # Solid line
    label='First Heatwave Day'
)

# Formatting
plt.title('First Heatwave Day per Year (June-August, 1940-2024)', fontsize=14)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Day of Year', fontsize=12)

# Customize Y-axis to show Day-Month format
day_ticks = np.arange(152, 245, 10)  # Approx range for June 1 to August 31
day_labels = [(pd.Timestamp('2024-01-01') + pd.Timedelta(days=i-1)).strftime('%d-%b') for i in day_ticks]
plt.yticks(ticks=day_ticks, labels=day_labels)

plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()