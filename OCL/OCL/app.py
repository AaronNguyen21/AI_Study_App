from flask import Flask, render_template, request, Blueprint
from OCL.OCL.constraintLearning import createSchedule, findHours

ocl_bp = Blueprint("ocl", __name__, url_prefix="/ocl")
@ocl_bp.route("/")
def index():
    return render_template('ocl.html')

@ocl_bp.route('/calculate_schedule', methods=['POST'])
def numStudyHours():
    try:
        previous_grade = int(request.form.get('previous_grade'))
        confidence = int(request.form.get('confidence'))
        target_grade = int(request.form.get('target_grade'))
        available_hours = float(request.form.get('available_hours'))

        recommended_hours = findHours(previous_grade, confidence, target_grade, available_hours)

        return render_template(
            'results.html',
            recommended_hours=f"{recommended_hours:.2f}",
            previous_grade=f"{previous_grade}",
            target_grade=f"{target_grade}",
            confidence=f"{confidence}",
            available_hours=f"{available_hours}"
        )

    except ValueError:
        return "Invalid input. Please ensure all fields are valid numbers.", 400

    except Exception as e:
        return f"An unexpected error occurred: {e}", 500


@ocl_bp.route('/input_availability', methods=['POST'])
def inputAvailable():
    try:
        numDays = int(request.form.get('numDays'))
        recommended_hours = float(request.form.get('recommended_hours'))

        return render_template(
            'schedule.html',
            numDays=numDays,
            recommended_hours=recommended_hours
        )

    except ValueError:
        return "Invalid input. Please ensure all fields are valid numbers.", 400

    except Exception as e:
        return f"An unexpected error occurred: {e}", 500


@ocl_bp.route('/generate_schedule', methods=['POST'])
def generateSchedule():
    try:
        recommended_hours_str = request.form.get('recommended_hours')
        num_days_total_str = request.form.get('num_days_total')

        if not recommended_hours_str or not num_days_total_str:
            return "Missing recommended hours or number of days.", 400

        recommended_hours = float(recommended_hours_str)
        num_days_total = int(num_days_total_str)

        available_hours_list = []
        for i in range(num_days_total):
            day_hours_str = request.form.get(f'day_{i}_hours')
            
            day_hours = []
            if day_hours_str:
                for hour_str_part in day_hours_str.split(','):
                    stripped_hour = hour_str_part.strip()
                    if stripped_hour:
                        try:
                            hour_val = int(stripped_hour)
                            day_hours.append(hour_val)
                        except ValueError:
                            raise ValueError("Contains non-integer or malformed parts.")
                    elif hour_str_part.strip() == '':
                        raise ValueError("Contains empty parts (e.g., from extra commas).")
            
            available_hours_list.append(day_hours)

        schedule_data = createSchedule(recommended_hours, num_days_total, available_hours_list)

        return render_template('RecommendedSchedule.html', schedule_data=schedule_data)

    except ValueError:
        return "Invalid input. Please ensure all hours are comma-separated numbers.", 400

    except Exception as e:
        return f"An unexpected error occurred: {e}", 500
    
