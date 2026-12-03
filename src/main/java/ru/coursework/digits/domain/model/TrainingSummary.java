package ru.coursework.digits.domain.model;

import java.util.List;

public record TrainingSummary(List<TrainingProgress> history, boolean cancelled,
                              int selectedEpoch, double initialAccuracy, double finalAccuracy) {
    public TrainingSummary {
        history = List.copyOf(history);
    }
}
