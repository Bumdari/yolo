import os
import sys
import logging
import argparse
import boto3

from sagemaker import Session
from sagemaker.model import ModelPackage
from sagemaker.model_card import ModelCard, ModelCardStatusEnum

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)

def parse_args():
    parser = argparse.ArgumentParser(description="Create a SageMaker Model Card from a Model Package ARN")
    parser.add_argument('--model-package-arn', type=str, required=True, help='ARN of the SageMaker Model Package')
    parser.add_argument('--model-card-name', type=str, default='example-model-card', help='Name of the Model Card to create')
    parser.add_argument('--status', type=str, default='PUBLISHED', choices=['DRAFT', 'PUBLISHED', 'APPROVED', 'ARCHIVED', 'PENDING_REVIEW'], help='Status of the Model Card')
    return parser.parse_args()

def create_model_card(model_package_arn: str, model_card_name: str, status: str):
    try:
        # Retrieve the AWS region
        region = boto3.session.Session().region_name
        if not region:
            logger.error("AWS region not found. Please ensure the region is configured properly.")
            sys.exit(1)
        else:
            logger.info(f"AWS Region: {region}")

        # Initialize SageMaker session with the specific region
        sagemaker_session = Session(boto_session=boto3.Session(region_name=region))
        logger.info("Initialized SageMaker session.")

        # Retrieve model package details
        mp_details = ModelPackage.from_model_package_arn(
            model_package_arn=model_package_arn,
            sagemaker_session=sagemaker_session,
        )
        logger.info(f"Retrieved Model Package details from ARN: {model_package_arn}")

        # Create a Model Card
        my_card = ModelCard(
            name=model_card_name,
            status=ModelCardStatusEnum[status.upper()],
            model_package_details=mp_details,
            sagemaker_session=sagemaker_session,
        )
        logger.info(f"Initialized Model Card with name: {model_card_name} and status: {status}")

        # Add basic description section
        my_card.model_overview = {
            "model_name": "Example Model",
            "model_version": "1.0",
            "model_description": "This model is used for demonstration purposes.",
            "problem_type": "Binary Classification",
            "algorithm_type": "Logistic Regression"
        }
        logger.info("Added Model Overview to the Model Card.")

        # Add intended uses section
        my_card.intended_uses = {
            "purpose_of_model": "To demonstrate the creation of a SageMaker Model Card.",
            "intended_uses": "Educational and demonstration purposes only.",
            "factors_affecting_model_efficiency": "Depends on the quality of the input data."
        }
        logger.info("Added Intended Uses to the Model Card.")

        # Add additional information section
        my_card.additional_information = {
            "ethical_considerations": "Ensure the model is used ethically and responsibly."
        }
        logger.info("Added Additional Information to the Model Card.")

        # Add metrics section
        my_card.metric_groups = [
            {
                "name": "Performance Metrics",
                "metric_data": [
                    {
                        "name": "Accuracy",
                        "type": "number",
                        "value": 0.95,
                        "notes": "Accuracy on the validation set."
                    },
                    {
                        "name": "Precision",
                        "type": "number",
                        "value": 0.93,
                        "notes": "Precision on the validation set."
                    }
                ]
            }
        ]
        logger.info("Added Metrics to the Model Card.")

        # Add business details section
        my_card.business_details = {
            "business_problem": "Enhance customer experience by predicting customer churn.",
            "business_stakeholders": "Customer Success Team, Marketing Team",
            "line_of_business": "Customer Relationship Management"
        }
        logger.info("Added Business Details to the Model Card.")

        # Optionally, add evaluation jobs
        # my_card.evaluation_details = [
        #     {
        #         "name": "Initial Evaluation",
        #         "evaluation_observation": "Model performs well on initial dataset.",
        #         "evaluation_job_arn": "arn:aws:sagemaker:region:account-id:processing-job/eval-job",
        #         "datasets": ["s3://your-bucket/dataset1", "s3://your-bucket/dataset2"],
        #         "metadata": {"key": "value"},
        #         "metric_groups": [
        #             {
        #                 "name": "Evaluation Metrics",
        #                 "metric_data": [
        #                     {"name": "F1 Score", "type": "number", "value": 0.90}
        #                 ]
        #             }
        #         ]
        #     }
        # ]
        # logger.info("Added Evaluation Details to the Model Card.")

        # Create the Model Card in SageMaker
        my_card.create()
        logger.info(f"Model Card '{model_card_name}' created successfully.")

    except KeyError as e:
        logger.error(f"Invalid status provided: {status}. Must be one of ['DRAFT', 'PUBLISHED', 'APPROVED', 'ARCHIVED', 'PENDING_REVIEW'].")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An error occurred while creating the Model Card: {e}")
        sys.exit(1)

def main():
    args = parse_args()
    create_model_card(
        model_package_arn=args.model_package_arn,
        model_card_name=args.model_card_name,
        status=args.status,
    )

if __name__ == "__main__":
    main()