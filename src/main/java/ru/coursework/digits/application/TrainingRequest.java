package ru.coursework.digits.application;

public record TrainingRequest(
        int epochs,
        int batchSize,
        double learningRate,
        int maximumTrainingSamples,
        int maximumValidationSamples
) {
    public TrainingRequest {
        if (epochs < 1 || epochs > 50) {
            throw new IllegalArgumentException("Число эпох должно быть от 1 до 50");
        }

        if (batchSize < 1 || batchSize > 512) {
            throw new IllegalArgumentException("Размер пакета должен быть от 1 до 512");
        }

        if (!Double.isFinite(learningRate) || learningRate <= 0 || learningRate > 1) {
            throw new IllegalArgumentException("Скорость обучения должна быть конечным числом в диапазоне (0; 1]");
        }

        if (maximumTrainingSamples < 1 || maximumValidationSamples < 1) {
            throw new IllegalArgumentException("Число примеров должно быть положительным");
        }
    }
}
