#!/usr/bin/env python3
"""
Visualization for Mixed-Precision Results
Generates 5 separate plots from results.csv
"""

import matplotlib.pyplot as plt
import pandas as pd

def plot_results():
    try:
        # Read results
        df = pd.read_csv('results.csv')
        
        # Extract data
        fp32_data = df[df['Precision'] == 'FP32']
        fp16_data = df[df['Precision'] == 'FP16_Scaled']
        batch_sizes = fp32_data['BatchSize'].values
        
        # ===================================================================
        # Plot 1: Runtime vs Batch Size (FP32 and FP16 on same plot)
        # ===================================================================
        plt.figure(figsize=(10, 6))
        plt.plot(batch_sizes, fp32_data['TimeMs'], 'o-', label='FP32', linewidth=2, markersize=8)
        plt.plot(batch_sizes, fp16_data['TimeMs'], 's-', label='FP16 Scaled', linewidth=2, markersize=8)
        plt.xlabel('Batch Size', fontsize=12)
        plt.ylabel('Execution Time (ms)', fontsize=12)
        plt.title('Runtime vs Batch Size', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('plot1_runtime_vs_batch_size.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: plot1_runtime_vs_batch_size.png")
        plt.close()
        
        # ===================================================================
        # Plot 2: Speedup vs Batch Size
        # ===================================================================
        speedups = fp32_data['TimeMs'].values / fp16_data['TimeMs'].values
        plt.figure(figsize=(10, 6))
        plt.plot(batch_sizes, speedups, '^-', linewidth=2, markersize=10)
        plt.axhline(y=1.0, linestyle='--', alpha=0.5, label='Baseline (1.0x)')
        plt.xlabel('Batch Size', fontsize=12)
        plt.ylabel('Speedup (FP32 time / FP16 time)', fontsize=12)
        plt.title('Speedup vs Batch Size', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('plot2_speedup_vs_batch_size.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: plot2_speedup_vs_batch_size.png")
        plt.close()
        
        # ===================================================================
        # Plot 3: Effective Memory Bandwidth vs Batch Size
        # ===================================================================
        if 'BandwidthGBps' in df.columns:
            fp32_bandwidth = fp32_data['BandwidthGBps'].values
            fp16_bandwidth = fp16_data['BandwidthGBps'].values
            
            plt.figure(figsize=(10, 6))
            plt.plot(batch_sizes, fp32_bandwidth, 'o-', label='FP32', linewidth=2, markersize=8)
            plt.plot(batch_sizes, fp16_bandwidth, 's-', label='FP16 Scaled', linewidth=2, markersize=8)
            plt.xlabel('Batch Size', fontsize=12)
            plt.ylabel('Effective Memory Bandwidth (GB/s)', fontsize=12)
            plt.title('Memory Bandwidth vs Batch Size', fontsize=14)
            plt.legend(fontsize=11)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('plot3_bandwidth_vs_batch_size.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: plot3_bandwidth_vs_batch_size.png")
            plt.close()
        else:
            print("⚠ Warning: BandwidthGBps column not found, skipping bandwidth plot")
        
        # ===================================================================
        # Plot 4: Max Error vs Batch Size
        # ===================================================================
        max_errors = fp16_data['MaxError'].values
        plt.figure(figsize=(10, 6))
        plt.semilogy(batch_sizes, max_errors, 'D-', linewidth=2, markersize=8)
        plt.xlabel('Batch Size', fontsize=12)
        plt.ylabel('Max Absolute Error (log scale)', fontsize=12)
        plt.title('Numerical Accuracy vs Batch Size', fontsize=14)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('plot4_max_error_vs_batch_size.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: plot4_max_error_vs_batch_size.png")
        plt.close()
        
        # ===================================================================
        # Plot 5: Bar chart comparing model memory footprint
        # ===================================================================
        memory_fp32 = 12.0  # MB (from CUDA code)
        memory_fp16 = 6.02  # MB (FP16 weights + scales)
        categories = ['FP32 Baseline', 'FP16 Scaled']
        memory_values = [memory_fp32, memory_fp16]
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(categories, memory_values, alpha=0.7, edgecolor='black', width=0.6)
        plt.ylabel('Memory Footprint (MB)', fontsize=12)
        plt.title('Model Memory Footprint Comparison', fontsize=14)
        plt.grid(True, axis='y')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, memory_values)):
            if i == 0:
                plt.text(bar.get_x() + bar.get_width()/2, val + 0.3, 
                        f'{val:.2f} MB', ha='center', fontsize=11, fontweight='bold')
            else:
                reduction = (1 - val/memory_fp32) * 100
                plt.text(bar.get_x() + bar.get_width()/2, val + 0.3,
                        f'{val:.2f} MB\n({reduction:.1f}% reduction)', 
                        ha='center', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('plot5_memory_footprint_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: plot5_memory_footprint_comparison.png")
        plt.close()
        
        print("\n✓ All plots generated successfully!")
        
    except FileNotFoundError:
        print("Error: results.csv not found. Run ./simple_mixed_precision first!")
    except Exception as e:
        print(f"Error creating charts: {e}")

if __name__ == '__main__':
    plot_results()