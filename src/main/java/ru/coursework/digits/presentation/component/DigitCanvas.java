package ru.coursework.digits.presentation.component;

import javafx.embed.swing.SwingFXUtils;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.image.Image;
import javafx.scene.image.WritableImage;
import javafx.scene.input.MouseEvent;
import javafx.scene.paint.Color;
import javafx.scene.shape.StrokeLineCap;

import java.awt.image.BufferedImage;
import java.util.Objects;

public final class DigitCanvas extends Canvas {
    private double previousX;
    private double previousY;
    private BufferedImage loadedImage;
    private Runnable onContentChanged = () -> {};

    public DigitCanvas(double size) {
        super(size, size);
        getStyleClass().add("digit-canvas");
        clear();
        setOnMousePressed(this::startStroke);
        setOnMouseDragged(this::continueStroke);
    }

    public void clear() {
        loadedImage = null;
        GraphicsContext graphics = getGraphicsContext2D();
        graphics.setFill(Color.WHITE);
        graphics.fillRect(0, 0, getWidth(), getHeight());
        graphics.setStroke(Color.rgb(244, 246, 250));
        graphics.setLineWidth(1);
        double cell = getWidth() / 28.0;

        for (int index = 1; index < 28; index++) {
            double position = index * cell;
            graphics.strokeLine(position, 0, position, getHeight());
            graphics.strokeLine(0, position, getWidth(), position);
        }

        onContentChanged.run();
    }

    public void setOnContentChanged(Runnable listener) {
        onContentChanged = Objects.requireNonNull(listener);
    }

    public void showImage(BufferedImage bufferedImage) {
        loadedImage = copyImage(bufferedImage);
        Image image = SwingFXUtils.toFXImage(bufferedImage, null);
        GraphicsContext graphics = getGraphicsContext2D();
        graphics.setFill(Color.WHITE);
        graphics.fillRect(0, 0, getWidth(), getHeight());
        double scale = Math.min(getWidth() / image.getWidth(), getHeight() / image.getHeight());
        double width = image.getWidth() * scale;
        double height = image.getHeight() * scale;
        double offsetX = (getWidth() - width) / 2.0;
        double offsetY = (getHeight() - height) / 2.0;
        graphics.drawImage(image, offsetX, offsetY, width, height);
        onContentChanged.run();
    }

    public BufferedImage snapshotImage() {
        if (loadedImage != null) {
            return copyImage(loadedImage);
        }

        WritableImage image = new WritableImage((int) getWidth(), (int) getHeight());
        snapshot(null, image);

        return SwingFXUtils.fromFXImage(image, null);
    }

    private void startStroke(MouseEvent event) {
        if (!event.isPrimaryButtonDown()) {
            return;
        }

        loadedImage = null;
        previousX = event.getX();
        previousY = event.getY();
        GraphicsContext graphics = preparePen();
        graphics.strokeLine(previousX, previousY, previousX + 0.1, previousY + 0.1);
        onContentChanged.run();
    }

    private void continueStroke(MouseEvent event) {
        if (!event.isPrimaryButtonDown()) {
            return;
        }

        loadedImage = null;
        GraphicsContext graphics = preparePen();
        graphics.strokeLine(previousX, previousY, event.getX(), event.getY());
        previousX = event.getX();
        previousY = event.getY();
        onContentChanged.run();
    }

    private GraphicsContext preparePen() {
        GraphicsContext graphics = getGraphicsContext2D();
        graphics.setStroke(Color.rgb(28, 36, 52));
        graphics.setLineWidth(25);
        graphics.setLineCap(StrokeLineCap.ROUND);

        return graphics;
    }

    private BufferedImage copyImage(BufferedImage source) {
        var colorModel = source.getColorModel();

        return new BufferedImage(colorModel, source.copyData(null), colorModel.isAlphaPremultiplied(), null);
    }
}
