# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: nicer plot styles
sns.set(style="whitegrid")

# --------------------------
# Task 1: Load and Explore Dataset
# --------------------------

try:
    # Load the local CSV file
    df = pd.read_csv("iris.csv")
    
    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")
    
    # Dataset info
    print("Dataset Info:")
    print(df.info(), "\n")
    
    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")
    
    # Clean dataset (Iris has no missing values, but just in case)
    df_clean = df.fillna(0)
    
except FileNotFoundError:
    print("Error: 'iris.csv' file not found.")
except pd.errors.ParserError:
    print("Error: Could not parse the CSV file.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")

# --------------------------
# Task 2: Basic Data Analysis
# --------------------------

# Statistical summary
print("Statistical Summary of Numerical Columns:")
print(df_clean.describe(), "\n")

# Group by species and compute mean of each numerical column
species_group = df_clean.groupby('species').mean()
print("Mean of numerical columns grouped by species:")
print(species_group, "\n")

# --------------------------
# Task 3: Data Visualization
# --------------------------

# 1️ Line Chart: Trend of sepal_length for each species
plt.figure(figsize=(10,5))
for specie in df_clean['species'].unique():
    subset = df_clean[df_clean['species'] == specie]
    plt.plot(subset.index, subset['sepal_length'], marker='o', label=specie)
plt.title("Line Chart: Sepal Length by Species")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2️ Bar Chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x=species_group.index, y=species_group['petal_length'])
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️ Histogram: Distribution of sepal_width
plt.figure(figsize=(8,5))
df_clean['sepal_width'].plot(kind='hist', bins=10, color='skyblue', edgecolor='black')
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️ Scatter Plot: Petal Length vs Petal Width
plt.figure(figsize=(8,5))
sns.scatterplot(data=df_clean, x='petal_length', y='petal_width', hue='species', palette='Set1')
plt.title("Scatter Plot: Petal Length vs Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.show()

# --------------------------
# Observations & Insights
# --------------------------
print("\nObservations:")
print("- Line chart: Sepal length trends show clear separation between species.")
print("- Bar chart: Petal lengths differ significantly by species.")
print("- Histogram: Sepal width is roughly normally distributed.")
print("- Scatter plot: Petal length and width show strong species-based clustering.")
