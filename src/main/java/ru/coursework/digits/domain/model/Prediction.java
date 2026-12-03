package ru.coursework.digits.domain.model;

import java.util.Arrays;

public record Prediction(int digit, double confidence, double[] probabilities) {
    public Prediction {
        if (digit < 0 || digit > 9 || probabilities == null || probabilities.length != 10) {
            throw new IllegalArgumentException("Некорректный результат распознавания");
        }
        probabilities = Arrays.copyOf(probabilities, probabilities.length);
    }

    public static Prediction from(double[] probabilities) {
        if (probabilities == null || probabilities.length != 10) {
            throw new IllegalArgumentException("Нейросеть должна вернуть 10 вероятностей");
        }

        int best = 0;

        for (int index = 1; index < probabilities.length; index++) {
            if (probabilities[index] > probabilities[best]) {
                best = index;
            }
        }

        return new Prediction(best, probabilities[best], probabilities);
    }

    @Override
    public double[] probabilities() {
        return Arrays.copyOf(probabilities, probabilities.length);
    }
}
