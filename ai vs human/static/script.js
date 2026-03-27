function analyzeText() {
    const text = document.getElementById("inputText").value;

    if (text.trim() === "") {
        alert("Please enter text!");
        return;
    }

    fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ text: text })
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("prediction").innerText = data.prediction;
        document.getElementById("confidence").innerText = data.confidence;
        document.getElementById("decision").innerText = data.decision;
    })
    .catch(err => console.error(err));
} 