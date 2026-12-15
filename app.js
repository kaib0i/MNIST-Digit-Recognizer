// Retrieve HTML elements

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const processed = document.getElementById("processed");
const processedCtx = processed.getContext("2d");

const predictButton = document.getElementById("predict");
const clearButton = document.getElementById("clear");

let drawing = false;


// Configure drawing canvas

ctx.strokeStyle = "white";
ctx.fillStyle = "white";
ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";


// Convert mouse or touch position to canvas coordinates

function getPosition(event) {

    const rect = canvas.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left - canvas.clientLeft)
            * canvas.width / canvas.clientWidth,

        y: (event.clientY - rect.top - canvas.clientTop)
            * canvas.height / canvas.clientHeight
    };
}


// Start drawing

canvas.addEventListener("pointerdown", event => {

    drawing = true;

    canvas.setPointerCapture(event.pointerId);

    const { x, y } = getPosition(event);

    ctx.beginPath();
    ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(x, y);
});


// Continue drawing

canvas.addEventListener("pointermove", event => {

    if (!drawing) return;

    const { x, y } = getPosition(event);

    ctx.lineTo(x, y);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x, y);
});


// Stop drawing

function stopDrawing() {

    drawing = false;
    ctx.beginPath();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);


// Image preprocessing

function preprocess() {

    const width = canvas.width;
    const height = canvas.height;

    const pixels = ctx.getImageData(
        0, 0, width, height
    ).data;

    let minX = width;
    let minY = height;
    let maxX = -1;
    let maxY = -1;


    // Identify handwritten digit boundaries

    for (let y = 0; y < height; y++) {

        for (let x = 0; x < width; x++) {

            const index = (y * width + x) * 4;

            if (pixels[index] * pixels[index + 3] / 255 > 0) {

                minX = Math.min(minX, x);
                minY = Math.min(minY, y);
                maxX = Math.max(maxX, x);
                maxY = Math.max(maxY, y);
            }
        }
    }


    // Check for empty canvas

    if (maxX === -1) return null;


    // Calculate digit dimensions

    const digitWidth = maxX - minX + 1;
    const digitHeight = maxY - minY + 1;


    // Resize to fit within 20 x 20 pixels

    const scale = Math.min(
        20 / digitWidth,
        20 / digitHeight
    );

    const newWidth = Math.max(
        1, Math.round(digitWidth * scale)
    );

    const newHeight = Math.max(
        1, Math.round(digitHeight * scale)
    );


    // Create black 28 x 28 image

    processedCtx.fillStyle = "black";
    processedCtx.fillRect(0, 0, 28, 28);

    processedCtx.imageSmoothingEnabled = true;
    processedCtx.imageSmoothingQuality = "high";


    // Center resized digit

    processedCtx.drawImage(
        canvas,
        minX, minY,
        digitWidth, digitHeight,
        Math.floor((28 - newWidth) / 2),
        Math.floor((28 - newHeight) / 2),
        newWidth, newHeight
    );


    // Extract and normalize pixel intensities

    const data = processedCtx.getImageData(
        0, 0, 28, 28
    ).data;

    const input = [];

    for (let i = 0; i < data.length; i += 4) {

        input.push(data[i] / 255.0);
    }

    return input;
}


// Display prediction probabilities

function displayProbabilities(probabilities) {

    const container = document.getElementById(
        "probabilities"
    );

    container.innerHTML = "";

    probabilities.forEach((probability, digit) => {

        const percentage = probability * 100;

        container.innerHTML += `
            <div class="probability-row">

                <span>${digit}</span>

                <div class="probability-track">

                    <div class="probability-bar"
                         style="width: ${percentage}%">
                    </div>

                </div>

                <span class="probability-value">
                    ${percentage.toFixed(2)}%
                </span>

            </div>
        `;
    });
}


// Predict handwritten digit

predictButton.addEventListener("click", () => {

    const input = preprocess();

    if (input === null) {

        alert("Draw a digit first.");
        return;
    }


    // Run neural network forward propagation

    const result = classify(input);


    // Display predicted digit

    document.getElementById("prediction").textContent =
        result.digit;

    document.getElementById("confidence").textContent =
        `Confidence: ${(result.confidence * 100).toFixed(2)}%`;


    // Display output probabilities

    displayProbabilities(result.probabilities);


    // Update neural network visualization

    updateNeuronMap(
        input,
        result.hiddenActivations,
        result.probabilities
    );
});


// Clear canvas and previous results

clearButton.addEventListener("click", () => {

    stopDrawing();

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    processedCtx.clearRect(0, 0, 28, 28);

    document.getElementById("prediction").textContent = "--";

    document.getElementById("confidence").textContent =
        "Confidence: --";

    document.getElementById("probabilities").innerHTML = "";


    // Reset neural network visualization

    updateNeuronMap();
});


// Initialize pretrained neural network

predictButton.disabled = true;

loadModel()
    .then(() => {

        predictButton.disabled = false;

        console.log("Ready to predict");
    })
    .catch(error => {

        console.error(error);

        document.getElementById("confidence").textContent =
            "Error loading model weights";
    });
