from transformers import pipeline
import json
classifier = pipeline('question-answering', model='deepset/roberta-base-squad2', tokenizer='deepset/roberta-base-squad2')
results=[]
#i have used this question to be able to have the whole name of the software or hardware
test_data = [
    {
        "context": "After upgrading to Ubuntu 22.04, the NVIDIA RTX 3060 GPU driver fails to initialize, causing the graphics subsystem to stop working.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "The Docker containers fail to start correctly on a system running on AMD Ryzen 7 5800X CPU due to virtualization support being disabled in BIOS.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "Users experience slow database queries in MySQL version 8.0 hosted on AWS EC2 t3.medium instance due to CPU resource limitations.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "After multiple system updates and network configuration changes, the Intel AX200 WiFi adapter stops connecting to wireless networks.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "Following a firmware upgrade, the Cisco Catalyst 9300 switch fails to forward packets correctly in the enterprise network environment.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "The Windows 11 system becomes unstable after installing corrupted NVIDIA GeForce driver version 551.86 causing display crashes.",
        "question": "Extract the full name of the hardware component causing the issue"
    },
    {
        "context": "A Kubernetes cluster deployed on AWS EKS shows pod scheduling failures due to misconfigured Intel Xeon CPU resource allocation.",
        "question": "Extract the full name of the hardware component causing the issue"
    }
]
for item in test_data:
    answer=classifier(context=item['context'],question=item['question'])
    results.append({'context':item['context'],
                    'question':item['question'],
                    "answer": answer["answer"],
                    "score": float(answer["score"])})

with open("results/qa_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Done! Results saved to qa_results.json")             
              
              
              
             




