from .prompt import SYSTEM_MESSAGE, USER_PROMPT
def format_data(sample):
  return {
      'messages':[
          {
              'role':'system',
              'content':[{'type':'text', 'text':SYSTEM_MESSAGE}]
          },
          {
              'role':'user',
              'content':[
                  {'type':'image', 'image':sample['image']},
                  {'type':'text', 'text':USER_PROMPT}
              ]
          },
          {
              'role':'assistant',
              'content':[{'type':'text', 'text':sample['output_label_json']}]
          }
      ]
  }

def count_parameters(model):
  total_parameters=sum(p.numel() for p in model.parameters())
  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad==True)
  frozen_parameters=total_parameters-trainable_parameters
  return total_parameters,trainable_parameters,frozen_parameters

def convert_message_to_list_of_images(messages):
  image_inputs=[]
  for msg in messages:
    content=msg.get('content',[])
    if not isinstance(content,list):
      content=[content]
    for element in content:
      if isinstance(element,dict) and ('image' in element or element.get('type')=='image'):
        if 'image' in element:
          image=element['image']
        else:
          image=element
        image_inputs.append(image.convert('RGB'))
  return image_inputs

