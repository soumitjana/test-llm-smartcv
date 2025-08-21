import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

def create_evaluation_flowchart():
    """
    Creates a flowchart PNG using matplotlib instead of Graphviz
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 20))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 24)
    ax.axis('off')
    
    # Define colors
    main_color = '#F9FAFB'
    main_border = '#E5E7EB'
    group_color = '#EEF2FF'
    group_border = '#C7D2FE'
    arrow_color = '#9CA3AF'
    feedback_arrow_color = '#10B981'  # Green for feedback loop
    validation_color = '#FEF3C7'  # Light yellow for validation path
    review_color = '#FECACA'  # Light red for review path
    
    def draw_box(x, y, width, height, text, box_type='main'):
        """Draw a rounded rectangle with text"""
        if box_type == 'validation':
            color = validation_color
            edge_color = '#F59E0B'
        elif box_type == 'review':
            color = review_color
            edge_color = '#DC2626'
        elif box_type == 'group':
            color = group_color
            edge_color = group_border
        else:
            color = main_color
            edge_color = main_border
        
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor=edge_color,
            linewidth=1.2
        )
        ax.add_patch(box)
        
        # Add text
        font_weight = 'bold' if box_type == 'group' else 'normal'
        ax.text(x + width/2, y + height/2, text, 
                ha='center', va='center', 
                fontsize=9, wrap=True,
                weight=font_weight)
    
    def draw_arrow(start_x, start_y, end_x, end_y, color=arrow_color, is_feedback=False):
        """Draw an arrow between two points"""
        linestyle = '--' if is_feedback else '-'
        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                   arrowprops=dict(arrowstyle='->', color=color, lw=1.4, linestyle=linestyle))
    
    # Main flow boxes
    boxes = [
        (4, 22, 4, 1, "1. Candidate Response", 'main'),
        (4, 20, 4, 1, "2. AI Evaluator\n(grades using rubric)", 'main'),
        (4, 18, 4, 1, "3. Evaluation Result + Explanation\n(stored)", 'main'),
    ]
    
    # Path A - Validation Layer boxes
    validation_boxes = [
        (0.5, 16, 3, 1, "4a. Validation Layer", 'group'),
        (0.2, 14.5, 1.6, 0.8, "Secondary LLM\nJudge Cross-Check", 'validation'),
        (2, 14.5, 1.6, 0.8, "Consistency\nVerification", 'validation'),
        (0.2, 13.5, 1.6, 0.8, "Bias Detection\nScan", 'validation'),
        (2, 13.5, 1.6, 0.8, "Historical Drift\nAnalysis", 'validation'),
        (0.5, 11.5, 3, 1.5, "5a. Metrics Generated\n• Confidence Scores\n• Quality Flags\n• System Health", 'validation'),
        (0.5, 9, 3, 1.5, "6a. Evaluation Report\n• AI Score & Reasoning\n• Validation Metrics\n• Quality Assurance", 'validation'),
    ]
    
    # Path B - Review boxes
    review_boxes = [
        (8, 16, 3, 1, "4b. Organization Member Review", 'group'),
        (8, 14, 3, 1.5, "Review Process\n• Accept/Adjust/Reject\n• Provide Feedback\n• Quality Assessment", 'review'),
        (8, 11.5, 3, 1.5, "5b. Feedback Collection\n• Member Adjustments\n• Quality Ratings\n• Comments & Notes", 'review'),
        (4, 8, 4, 2, "7. Feedback Loop & Continuous Improvement\n• Creates ground-truth dataset\n• AI Evaluator retrains/retunes\n• System Performance Monitoring", 'main'),
    ]
    
    # Draw all boxes
    for x, y, width, height, text, box_type in boxes:
        draw_box(x, y, width, height, text, box_type)
    
    for x, y, width, height, text, box_type in validation_boxes:
        draw_box(x, y, width, height, text, box_type)
    
    for x, y, width, height, text, box_type in review_boxes:
        draw_box(x, y, width, height, text, box_type)
    
    # Main flow arrows
    main_arrows = [
        (6, 22, 6, 21),      # 1 -> 2
        (6, 20, 6, 19),      # 2 -> 3
    ]
    
    for start_x, start_y, end_x, end_y in main_arrows:
        draw_arrow(start_x, start_y, end_x, end_y)
    
    # Path A - Validation flow arrows
    validation_flow = [
        (4, 18.5, 2, 17),    # 3 -> 4a
        (2, 16, 2, 15.3),    # 4a -> validation sub-components
        (2, 14.5, 2, 12.5),  # validation -> 5a
        (2, 11.5, 2, 10.5),  # 5a -> 6a
    ]
    
    for start_x, start_y, end_x, end_y in validation_flow:
        draw_arrow(start_x, start_y, end_x, end_y, color='#F59E0B')
    
    # Path B - Review flow arrows
    review_flow = [
        (8, 18.5, 9.5, 17),  # 3 -> 4b
        (9.5, 16, 9.5, 15.5), # 4b -> review process
        (9.5, 14, 9.5, 13),   # review -> 5b
        (8, 12.2, 6, 9),      # 5b -> 7
    ]
    
    for start_x, start_y, end_x, end_y in review_flow:
        draw_arrow(start_x, start_y, end_x, end_y, color='#DC2626')
    
    # Feedback loop from step 7 back to step 2
    feedback_points = [
        (4, 9),        # Start from left of step 7
        (1, 9),        # Go far left
        (1, 20.5),     # Go up to step 2 level
        (4, 20.5)      # Connect to step 2
    ]
    
    # Draw feedback path segments
    for i in range(len(feedback_points) - 1):
        start_x, start_y = feedback_points[i]
        end_x, end_y = feedback_points[i + 1]
        draw_arrow(start_x, start_y, end_x, end_y, color=feedback_arrow_color, is_feedback=True)
    
    # Add title
    ax.text(6, 23.5, 'AI Interview Evaluator - Dual Path Validation Pipeline', 
            ha='center', va='center', fontsize=16, weight='bold')
    
    # Add path labels
    ax.text(2, 17.5, 'Path A:\nValidation & Metrics', ha='center', va='center', 
            fontsize=9, color='#F59E0B', weight='bold', 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='#FEF3C7', edgecolor='#F59E0B'))
    
    ax.text(9.5, 17.5, 'Path B:\nHuman Review', ha='center', va='center', 
            fontsize=9, color='#DC2626', weight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='#FECACA', edgecolor='#DC2626'))
    
    ax.text(0.5, 19, 'Feedback\nLoop', ha='center', va='center', 
            fontsize=8, color=feedback_arrow_color, weight='bold', rotation=90)
    
    # Add explanatory note
    ax.text(6, 6, 'Two parallel paths process the evaluation:\nPath A generates automated metrics and reports\nPath B collects human feedback for continuous improvement', 
            ha='center', va='center', fontsize=10, style='italic', color='#6B7280',
            bbox=dict(boxstyle="round,pad=0.5", facecolor='#F3F4F6', edgecolor='#D1D5DB'))
    
    plt.tight_layout()
    plt.savefig(r'c:\Users\LENOVO\test_smartcv\docs\evaluation_flowchart.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("Dual-path flowchart saved to: c:\\Users\\LENOVO\\test_smartcv\\docs\\evaluation_flowchart.png")

if __name__ == "__main__":
    create_evaluation_flowchart()