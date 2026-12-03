package ru.coursework.digits.domain.model;

public record TrainingProgress(
        int epoch,
        int totalEpochs,
        double trainingLoss,
        double validationAccuracy
) {
}
