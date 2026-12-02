def calculate_accuracy(correct, total):
    if total == 0:
        return 0.0

    accuracy = (correct / total) * 100

    return round(accuracy, 2)
